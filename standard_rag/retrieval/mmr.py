"""MMR（Maximal Marginal Relevance）多样性去冗余。

设计文档 §4 第 112 行 + §8 第 5 步：MMR 去冗余（λ=0.5）。
独立模块，供 HybridRetriever 调用。
"""

from __future__ import annotations

import concurrent.futures
import math

from standard_rag.core.interfaces import Embedder
from standard_rag.core.types import Chunk


def mmr(
    chunks: list[Chunk],
    scores: dict[str, float],
    top_k: int,
    lambda_: float = 0.5,
    embedder: Embedder | None = None,
) -> list[Chunk]:
    """在相关度与多样性间折中选取 top_k 个 chunk。"""
    if not chunks:
        return []
    if not embedder or len(chunks) == 1:
        return sorted(chunks, key=lambda c: scores.get(c.chunk_id, 0.0), reverse=True)[:top_k]

    # 批量获取所有 chunk 的向量（并发调用 embedder）
    contents = [c.content for c in chunks]
    vecs_list = embedder.embed(contents)
    vecs = {c.chunk_id: vecs_list[i] for i, c in enumerate(chunks)}

    selected: list[Chunk] = []
    remaining = list(chunks)
    while remaining and len(selected) < top_k:
        best: Chunk | None = None
        best_score = -math.inf
        for c in remaining:
            rel = scores.get(c.chunk_id, 0.0)
            if selected:
                sims = [_cosine(vecs[c.chunk_id], vecs[s.chunk_id]) for s in selected]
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


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)