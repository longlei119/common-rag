"""检索结果相关度评分器（Grader）。

v0.1 用关键词重叠 + 简单评分；v2 接 LLM-as-Judge。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from standard_rag.core.types import RetrievalResult

_TOKEN = re.compile(r"\w+|[一-鿿]")
_LABELS = ("relevant", "ambiguous", "irrelevant")


@dataclass
class GradeResult:
    label: str          # relevant | ambiguous | irrelevant
    score: float        # 0.0 ~ 1.0
    best_doc_id: str | None = None


class Grader:
    """基于 token 重叠的相关度评分。"""

    def __init__(self, relevant_thresh: float = 0.25, ambiguous_thresh: float = 0.1) -> None:
        self.relevant_thresh = relevant_thresh
        self.ambiguous_thresh = ambiguous_thresh

    def grade(self, query: str, results: list[RetrievalResult]) -> GradeResult:
        if not results:
            return GradeResult(label="irrelevant", score=0.0, best_doc_id=None)
        q_tokens = set(_TOKEN.findall(query.lower()))
        if not q_tokens:
            return GradeResult(label="irrelevant", score=0.0, best_doc_id=results[0].chunk.doc_id)

        best_score = 0.0
        best_doc_id = results[0].chunk.doc_id
        for r in results:
            d_tokens = set(_TOKEN.findall(r.chunk.content.lower()))
            if not d_tokens:
                continue
            overlap = len(q_tokens & d_tokens) / len(q_tokens)
            # overlap 为主，retrieval score 仅在 overlap>0 时加权
            combined = overlap * (0.7 + 0.3 * min(r.score, 1.0))
            if combined > best_score:
                best_score = combined
                best_doc_id = r.chunk.doc_id

        if best_score >= self.relevant_thresh:
            label = "relevant"
        elif best_score >= self.ambiguous_thresh:
            label = "ambiguous"
        else:
            label = "irrelevant"
        return GradeResult(label=label, score=best_score, best_doc_id=best_doc_id)
