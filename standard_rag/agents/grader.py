"""检索结果相关度评分器（Grader）。

v0.1 用关键词重叠 + 简单评分；v2 接 LLM-as-Judge。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from standard_rag.core.types import RetrievalResult

_LATIN_TOKEN = re.compile(r"[a-z0-9_]+")
_CJK_TEXT = re.compile(r"[\u4e00-\u9fff]+")
_LABELS = ("relevant", "ambiguous", "irrelevant")


def _tokens(text: str) -> set[str]:
    """提取中英文混合 token；中文补充字符和 2/3-gram 以支持实体名匹配。"""
    text = text.lower()
    tokens = set(_LATIN_TOKEN.findall(text))
    for match in _CJK_TEXT.findall(text):
        tokens.update(match)
        tokens.update(match[i:i + 1] for i in range(len(match)))
        tokens.update(match[i:i + 2] for i in range(max(len(match) - 1, 0)))
        tokens.update(match[i:i + 3] for i in range(max(len(match) - 2, 0)))
    return {t for t in tokens if t}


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
        q_tokens = _tokens(query)
        if not q_tokens:
            return GradeResult(label="irrelevant", score=0.0, best_doc_id=results[0].chunk.doc_id)

        best_score = 0.0
        best_doc_id = results[0].chunk.doc_id
        for r in results:
            d_tokens = _tokens(r.chunk.content)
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
