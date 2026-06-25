"""检索质量指标。"""

from __future__ import annotations

import math

from standard_rag.core.types import RetrievalResult


def recall_at_k(results: list[RetrievalResult], positive_doc_ids: list[str], k: int) -> float:
    if not positive_doc_ids:
        return 0.0
    top_doc_ids = {r.chunk.doc_id for r in results[:k]}
    hits = len(top_doc_ids & set(positive_doc_ids))
    return hits / len(positive_doc_ids)


def mrr_at_k(results: list[RetrievalResult], positive_doc_ids: list[str], k: int) -> float:
    positives = set(positive_doc_ids)
    for i, r in enumerate(results[:k], start=1):
        if r.chunk.doc_id in positives:
            return 1.0 / i
    return 0.0


def ndcg_at_k(results: list[RetrievalResult], positive_doc_ids: list[str], k: int) -> float:
    positives = set(positive_doc_ids)
    if not positives:
        return 0.0
    # DCG：binary relevance
    dcg = 0.0
    for i, r in enumerate(results[:k], start=1):
        if r.chunk.doc_id in positives:
            dcg += 1.0 / math.log2(i + 1)
    # IDCG：理想排序，所有相关文档排最前
    n_rel = min(len(positives), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg
