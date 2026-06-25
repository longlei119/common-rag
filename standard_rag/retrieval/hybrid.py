"""混合检索：BM25 + Dense 并行召回 → RRF 融合 → MMR 去冗余。"""

from __future__ import annotations

import math
from typing import Any

from standard_rag.core.interfaces import Embedder, KeywordStore, Retriever, VectorStore
from standard_rag.core.types import Chunk, Query, RetrievalResult
from standard_rag.stores.vector.inmemory import _match_filters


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


def mmr(chunks: list[Chunk], scores: dict[str, float], top_k: int,
        lambda_: float = 0.5, embedder: Embedder | None = None) -> list[Chunk]:
    """Maximal Marginal Relevance：在相关度与多样性间折中。"""
    if not chunks:
        return []
    if not embedder or len(chunks) == 1:
        # 退化：按分数排序
        return sorted(chunks, key=lambda c: scores.get(c.chunk_id, 0.0), reverse=True)[:top_k]
    vecs = {c.chunk_id: embedder.embed([c.content])[0] for c in chunks}
    selected: list[Chunk] = []
    remaining = list(chunks)
    while remaining and len(selected) < top_k:
        best: Chunk | None = None
        best_score = -math.inf
        for c in remaining:
            rel = scores.get(c.chunk_id, 0.0)
            if selected:
                sims = [_cos(vecs[c.chunk_id], vecs[s.chunk_id]) for s in selected]
                div = max(sims)
            else:
                div = 0.0
            mmr_score = lambda_ * rel - (1 - lambda_) * div
            if mmr_score > best_score:
                best_score = mmr_score
                best = c
        if best is None:
            break
        selected.append(best)
        remaining.remove(best)
    return selected


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class HybridRetriever(Retriever):
    """BM25 + Dense 并行召回 → RRF 融合 → MMR 去冗余。"""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        rrf_k: int = 60,
        mmr_lambda: float = 0.5,
        candidate_multiplier: int = 4,
        use_mmr: bool = True,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda
        self.candidate_multiplier = candidate_multiplier
        self.use_mmr = use_mmr

    def retrieve(self, query: Query) -> list[RetrievalResult]:
        q = query.query.strip()
        if not q:
            return []
        filters = self._build_filters(query)
        candidate_k = query.top_k * self.candidate_multiplier

        # 并行召回（这里同步实现，语义上等价）
        dense_hits = self.vector_store.search(
            self.embedder.embed([q])[0], top_k=candidate_k, filters=filters,
        )
        sparse_hits = self.keyword_store.search(q, top_k=candidate_k, filters=filters)

        dense_ranking = [c.chunk_id for c, _ in dense_hits]
        sparse_ranking = [c.chunk_id for c, _ in sparse_hits]
        fused = rrf([dense_ranking, sparse_ranking], k=self.rrf_k)

        # 收集 chunk 对象与各路原始分数
        chunk_map: dict[str, Chunk] = {c.chunk_id: c for c, _ in dense_hits}
        chunk_map.update({c.chunk_id: c for c, _ in sparse_hits})
        dense_scores = {c.chunk_id: s for c, s in dense_hits}
        sparse_scores = {c.chunk_id: s for c, s in sparse_hits}

        candidates = [chunk_map[cid] for cid in fused if cid in chunk_map]
        candidates.sort(key=lambda c: fused.get(c.chunk_id, 0.0), reverse=True)
        candidates = candidates[: max(query.top_k * 2, query.top_k)]

        if self.use_mmr and len(candidates) > query.top_k:
            top_chunks = mmr(candidates, fused, query.top_k,
                             lambda_=self.mmr_lambda, embedder=self.embedder)
        else:
            top_chunks = candidates[:query.top_k]

        return [
            RetrievalResult(
                chunk=c,
                score=fused.get(c.chunk_id, 0.0),
                scores={
                    "bm25": sparse_scores.get(c.chunk_id, 0.0),
                    "dense": dense_scores.get(c.chunk_id, 0.0),
                    "fused": fused.get(c.chunk_id, 0.0),
                },
            )
            for c in top_chunks
        ]

    def _build_filters(self, query: Query) -> dict[str, Any]:
        filters: dict[str, Any] = {"tenant_id": query.tenant_id}
        if query.kb_ids:
            # 多 kb 取并集；store 层按 kb_id 单值过滤，这里取第一个简化
            filters["kb_id"] = query.kb_ids[0]
        if query.user_groups:
            filters["access_groups"] = query.user_groups
        filters.update(query.filters)
        return filters
