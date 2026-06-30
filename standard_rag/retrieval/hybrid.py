"""混合检索：BM25 + Dense 并行召回 → RRF 融合 → Rerank → MMR → 同源限流。

设计文档 §8 检索流程：
1. 并行召回（BM25 + Dense，各 top 3-5×K）
2. RRF 融合（默认 k=60）→ top 1.5×K
3. Cross-Encoder Rerank（可选，配置 reranker.provider 后启用）→ top K
4. MMR 去冗余（λ=0.5）→ top K
5. 同源限流（同 doc 最多 N 条）
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from standard_rag.core.interfaces import Embedder, KeywordStore, Reranker, Retriever, VectorStore
from standard_rag.core.types import Chunk, Query, RetrievalResult, TraceStep, TraceInfo
from standard_rag.retrieval.filters import apply_same_doc_limit, build_filters
from standard_rag.retrieval.mmr import mmr

if TYPE_CHECKING:
    from standard_rag.cache.semantic_cache import SemanticCache
    from standard_rag.ingest.incremental import IncrementalManager


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> dict[str, float]:
    """Reciprocal Rank Fusion：多路排名融合。

    rankings: 每路按相关度降序的 chunk_id 列表
    返回 {chunk_id: fused_score}
    """
    if not rankings:
        return {}
    if weights is None:
        weights = [1.0] * len(rankings)
    assert len(weights) == len(rankings)
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return scores


def _metadata_terms(text: str | None) -> list[str]:
    import re

    if not text:
        return []
    value = str(text).lower()
    value = re.sub(r"[\\/|:：,，;；()（）\[\]【】._-]+", " ", value)
    value = re.sub(r"\b\d+(?:\.\d+)*\b", " ", value)
    terms = re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", value)
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        if term not in seen:
            out.append(term)
            seen.add(term)
    return out


def _metadata_match_bonus(query: str, chunk: Chunk) -> float:
    normalized_query = query.lower().replace(" ", "")
    if not normalized_query:
        return 0.0

    section_hits = sum(
        1 for term in _metadata_terms(chunk.section)
        if term in normalized_query or normalized_query in term
    )

    title_hits = 0
    for key in ("doc_name", "file_name", "filename", "title"):
        title_hits += sum(
            1 for term in _metadata_terms(chunk.meta.get(key))
            if term in normalized_query or normalized_query in term
        )

    bonus = min(section_hits, 3) * 0.02 + min(title_hits, 2) * 0.01
    return min(bonus, 0.08)


class HybridRetriever(Retriever):
    """BM25 + Dense 并行召回 → RRF 融合 → Rerank → MMR → 同源限流。"""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        rrf_k: int = 60,
        use_rrf: bool = True,
        mmr_lambda: float = 0.5,
        candidate_multiplier: int = 4,
        min_candidate_k: int = 40,
        use_mmr: bool = False,
        reranker: Reranker | None = None,
        max_per_doc: int = 0,
        cache: "SemanticCache | None" = None,
        incremental: "IncrementalManager | None" = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.rrf_k = rrf_k
        self.use_rrf = use_rrf
        self.mmr_lambda = mmr_lambda
        self.candidate_multiplier = candidate_multiplier
        self.min_candidate_k = min_candidate_k
        self.use_mmr = use_mmr
        self.reranker = reranker
        self.max_per_doc = max_per_doc
        self.cache = cache
        self.incremental = incremental
        self.last_cache_hit: bool = False
        self.last_trace: TraceInfo | None = None  # 最近一次执行的轨迹

    def retrieve(self, query: Query) -> list[RetrievalResult]:
        import time as _time
        q = query.query.strip()
        if not q:
            return []
        self.last_cache_hit = False
        self.last_trace = None

        # use_cache 控制是否使用语义缓存（默认 True）
        use_cache = query.use_cache if query.use_cache is not None else True

        # 语义缓存命中：直接回填 chunk_ids
        if use_cache and self.cache is not None and self.incremental is not None:
            cache_start = _time.perf_counter()
            kb_id = (query.filters or {}).get("kb_id", "default")
            kb_version = self.incremental.version(kb_id)
            cached_ids = self.cache.get(
                query=q, tenant_id=query.tenant_id, kb_version=kb_version,
            )
            if cached_ids is not None:
                get_start = _time.perf_counter()
                chunks = self.vector_store.get_by_ids(cached_ids)
                get_latency = (_time.perf_counter() - get_start) * 1000
                if chunks:
                    self.last_cache_hit = True
                    cache_latency = (_time.perf_counter() - cache_start) * 1000
                    order = {c.chunk_id: i for i, c in enumerate(chunks)}
                    chunks.sort(key=lambda c: order.get(c.chunk_id, 1 << 30))
                    self.last_trace = TraceInfo(
                        steps=[TraceStep(
                            step="cache_hit",
                            latency_ms=cache_latency,
                            params={"kb_id": kb_id, "kb_version": kb_version},
                            input_count=1,
                            output_count=len(chunks),
                            details={"get_latency_ms": get_latency},
                        )],
                        total_latency_ms=cache_latency,
                        cache_hit=True,
                    )
                    return [
                        RetrievalResult(chunk=c, score=1.0, scores={"cache": 1.0})
                        for c in chunks
                    ]
        results = self._retrieve_inner(query)
        # 写入缓存（仅存 chunk_ids）
        if use_cache and self.cache is not None and self.incremental is not None and results:
            kb_id = (query.filters or {}).get("kb_id", "default")
            kb_version = self.incremental.version(kb_id)
            self.cache.put(
                query=q, tenant_id=query.tenant_id, kb_version=kb_version,
                chunk_ids=[r.chunk.chunk_id for r in results],
            )
        return results

    def _retrieve_inner(self, query: Query) -> list[RetrievalResult]:
        import time as _time
        trace_steps: list[TraceStep] = []
        total_start = _time.perf_counter()

        q = query.query.strip()
        filters = build_filters(query)
        candidate_k = max(query.top_k * self.candidate_multiplier, self.min_candidate_k)

        # ① Embedding
        emb_start = _time.perf_counter()
        query_vec = self.embedder.embed([q])[0]
        emb_latency = (_time.perf_counter() - emb_start) * 1000
        trace_steps.append(TraceStep(
            step="embedding",
            latency_ms=emb_latency,
            params={"model": self.embedder.name(), "dim": self.embedder.dim()},
            input_count=1,
            output_count=1,
        ))

        # ② 并行召回
        vec_start = _time.perf_counter()
        dense_hits = self.vector_store.search(query_vec, top_k=candidate_k, filters=filters)
        vec_latency = (_time.perf_counter() - vec_start) * 1000
        top_dense_scores = [s for _, s in dense_hits[:3]] if dense_hits else []
        trace_steps.append(TraceStep(
            step="dense_search",
            latency_ms=vec_latency,
            params={"top_k": candidate_k, "collection": getattr(self.vector_store, 'collection_name', 'unknown')},
            input_count=1,
            output_count=len(dense_hits),
            details={"top_scores": [round(s, 3) for s in top_dense_scores]},
        ))

        kw_start = _time.perf_counter()
        sparse_hits = self.keyword_store.search(q, top_k=candidate_k, filters=filters)
        kw_latency = (_time.perf_counter() - kw_start) * 1000
        trace_steps.append(TraceStep(
            step="bm25_search",
            latency_ms=kw_latency,
            params={"top_k": candidate_k},
            input_count=1,
            output_count=len(sparse_hits),
        ))

        # ③ RRF 融合（可选）
        if self.use_rrf:
            rrf_start = _time.perf_counter()
            dense_ranking = [c.chunk_id for c, _ in dense_hits]
            sparse_ranking = [c.chunk_id for c, _ in sparse_hits]
            fused = rrf([dense_ranking, sparse_ranking], k=self.rrf_k)
            rrf_latency = (_time.perf_counter() - rrf_start) * 1000

            chunk_map: dict[str, Chunk] = {c.chunk_id: c for c, _ in dense_hits}
            chunk_map.update({c.chunk_id: c for c, _ in sparse_hits})
            dense_scores = {c.chunk_id: s for c, s in dense_hits}
            sparse_scores = {c.chunk_id: s for c, s in sparse_hits}
            metadata_scores = {
                cid: _metadata_match_bonus(q, chunk)
                for cid, chunk in chunk_map.items()
            }
            for cid, bonus in metadata_scores.items():
                if bonus:
                    fused[cid] = fused.get(cid, 0.0) + bonus

            candidates = [chunk_map[cid] for cid in fused if cid in chunk_map]
            candidates.sort(key=lambda c: fused.get(c.chunk_id, 0.0), reverse=True)
            trace_steps.append(TraceStep(
                step="rrf_fusion",
                latency_ms=rrf_latency,
                params={"k": self.rrf_k, "metadata_boost": True},
                input_count=len(dense_hits) + len(sparse_hits),
                output_count=len(candidates),
            ))
        else:
            # 不使用 RRF，直接按 dense 分数排序
            chunk_map: dict[str, Chunk] = {c.chunk_id: c for c, _ in dense_hits}
            dense_scores = {c.chunk_id: s for c, s in dense_hits}
            sparse_scores: dict[str, float] = {}
            fused: dict[str, float] = {}
            metadata_scores: dict[str, float] = {}
            candidates = [c for c, _ in sorted(dense_hits, key=lambda x: x[1], reverse=True)]
            trace_steps.append(TraceStep(
                step="skip_rrf",
                latency_ms=0,
                params={"use_rrf": False},
                input_count=len(dense_hits),
                output_count=len(candidates),
                details={"note": "仅使用 dense 检索结果"},
            ))

        # ④ Rerank（可选）
        rerank_scores: dict[str, float] = {}
        reranker_active = self.reranker is not None and candidates
        if reranker_active:
            rerank_start = _time.perf_counter()
            ranked = self.reranker.rerank(q, candidates, top_k=max(query.top_k * 2, query.top_k))
            rerank_latency = (_time.perf_counter() - rerank_start) * 1000
            candidates = [c for c, _ in ranked]
            for c, s in ranked:
                rerank_scores[c.chunk_id] = s
            trace_steps.append(TraceStep(
                step="rerank",
                latency_ms=rerank_latency,
                params={"model": self.reranker.name() if hasattr(self.reranker, 'name') else 'unknown'},
                input_count=len(chunk_map),
                output_count=len(candidates),
                details={"top_scores": [round(s, 3) for _, s in ranked[:3]] if ranked else []},
            ))

        # ⑤ MMR 去冗余
        mmr_scores = rerank_scores if reranker_active else fused
        use_mmr = self.use_mmr if query.use_mmr is None else query.use_mmr
        before_mmr = len(candidates)
        if use_mmr and len(candidates) > query.top_k:
            mmr_start = _time.perf_counter()
            top_chunks = mmr(candidates, mmr_scores, query.top_k,
                             lambda_=self.mmr_lambda, embedder=self.embedder)
            mmr_latency = (_time.perf_counter() - mmr_start) * 1000
            trace_steps.append(TraceStep(
                step="mmr",
                latency_ms=mmr_latency,
                params={"lambda": self.mmr_lambda, "top_k": query.top_k},
                input_count=before_mmr,
                output_count=len(top_chunks),
            ))
        else:
            top_chunks = candidates[:query.top_k]

        # ⑥ 同源限流
        before_limit = len(top_chunks)
        if self.max_per_doc > 0 and not use_mmr:
            top_chunks = apply_same_doc_limit(candidates, max_per_doc=self.max_per_doc)[:query.top_k]
        elif self.max_per_doc > 0:
            top_chunks = apply_same_doc_limit(top_chunks, max_per_doc=self.max_per_doc)
        if before_limit != len(top_chunks):
            trace_steps.append(TraceStep(
                step="same_doc_limit",
                latency_ms=0,
                params={"max_per_doc": self.max_per_doc},
                input_count=before_limit,
                output_count=len(top_chunks),
            ))

        # 保存 trace
        total_latency = (_time.perf_counter() - total_start) * 1000
        self.last_trace = TraceInfo(
            steps=trace_steps,
            total_latency_ms=total_latency,
            cache_hit=False,
        )

        # 最终 score：优先用 rerank score，其次用 RRF/metadata 融合分数。
        final_score = (lambda c: rerank_scores.get(c.chunk_id, 0.0)) if reranker_active \
            else (lambda c: fused.get(c.chunk_id, dense_scores.get(c.chunk_id, 0.0)))
        return [
            RetrievalResult(
                chunk=c,
                score=final_score(c),
                scores={
                    "bm25": sparse_scores.get(c.chunk_id, 0.0),
                    "dense": dense_scores.get(c.chunk_id, 0.0),
                    "fused": fused.get(c.chunk_id, 0.0),
                    "metadata": metadata_scores.get(c.chunk_id, 0.0),
                    "rerank": rerank_scores.get(c.chunk_id, 0.0),
                },
            )
            for c in top_chunks
        ]
