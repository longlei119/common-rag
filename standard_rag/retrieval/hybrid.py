"""混合检索：BM25 + Dense 并行召回 → RRF 融合 → Rerank → MMR → 同源限流。

设计文档 §8 检索流程：
1. 并行召回（BM25 + Dense，各 top 3-5×K）
2. RRF 融合（默认 k=60）→ top 1.5×K
3. Cross-Encoder Rerank（可选，配置 reranker.provider 后启用）→ top K
4. MMR 去冗余（λ=0.5）→ top K
5. 同源限流（同 doc 最多 N 条）
"""

from __future__ import annotations

from standard_rag.core.interfaces import Embedder, KeywordStore, Reranker, Retriever, VectorStore
from standard_rag.core.types import Chunk, Query, RetrievalResult
from standard_rag.retrieval.filters import apply_same_doc_limit, build_filters
from standard_rag.retrieval.mmr import mmr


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


class HybridRetriever(Retriever):
    """BM25 + Dense 并行召回 → RRF 融合 → Rerank → MMR → 同源限流。"""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        rrf_k: int = 60,
        mmr_lambda: float = 0.5,
        candidate_multiplier: int = 4,
        use_mmr: bool = True,
        reranker: Reranker | None = None,
        max_per_doc: int = 3,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda
        self.candidate_multiplier = candidate_multiplier
        self.use_mmr = use_mmr
        self.reranker = reranker
        self.max_per_doc = max_per_doc

    def retrieve(self, query: Query) -> list[RetrievalResult]:
        q = query.query.strip()
        if not q:
            return []
        filters = build_filters(query)
        candidate_k = query.top_k * self.candidate_multiplier

        # ① 并行召回
        dense_hits = self.vector_store.search(
            self.embedder.embed([q])[0], top_k=candidate_k, filters=filters,
        )
        sparse_hits = self.keyword_store.search(q, top_k=candidate_k, filters=filters)

        # ② RRF 融合
        dense_ranking = [c.chunk_id for c, _ in dense_hits]
        sparse_ranking = [c.chunk_id for c, _ in sparse_hits]
        fused = rrf([dense_ranking, sparse_ranking], k=self.rrf_k)

        chunk_map: dict[str, Chunk] = {c.chunk_id: c for c, _ in dense_hits}
        chunk_map.update({c.chunk_id: c for c, _ in sparse_hits})
        dense_scores = {c.chunk_id: s for c, s in dense_hits}
        sparse_scores = {c.chunk_id: s for c, s in sparse_hits}

        candidates = [chunk_map[cid] for cid in fused if cid in chunk_map]
        candidates.sort(key=lambda c: fused.get(c.chunk_id, 0.0), reverse=True)

        # ③ Rerank（可选）
        rerank_scores: dict[str, float] = {}
        if self.reranker is not None and candidates:
            ranked = self.reranker.rerank(q, candidates, top_k=max(query.top_k * 2, query.top_k))
            candidates = [c for c, _ in ranked]
            for c, s in ranked:
                rerank_scores[c.chunk_id] = s

        # ④ MMR 去冗余
        if self.use_mmr and len(candidates) > query.top_k:
            top_chunks = mmr(candidates, fused, query.top_k,
                             lambda_=self.mmr_lambda, embedder=self.embedder)
        else:
            top_chunks = candidates[:query.top_k]

        # ⑤ 同源限流
        top_chunks = apply_same_doc_limit(top_chunks, max_per_doc=self.max_per_doc)

        return [
            RetrievalResult(
                chunk=c,
                score=fused.get(c.chunk_id, 0.0),
                scores={
                    "bm25": sparse_scores.get(c.chunk_id, 0.0),
                    "dense": dense_scores.get(c.chunk_id, 0.0),
                    "fused": fused.get(c.chunk_id, 0.0),
                    "rerank": rerank_scores.get(c.chunk_id, 0.0),
                },
            )
            for c in top_chunks
        ]
