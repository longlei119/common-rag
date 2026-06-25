"""Adaptive Router：判定是否升级到 Agentic RAG。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from standard_rag.core.types import Query, RetrievalResult

# 多跳/对比/时间维度等复杂查询特征
_COMPLEX_PATTERNS = [
    r"对比", r"比较", r"区别", r"差异",
    r"vs\.?", r"versus",
    r"多年", r"三年", r"五年", r"趋势",
    r"共同", r"交集", r"关系",
    r"为什么", r"如何", r"怎么",
    r"分析",
]
_COMPLEX_RE = re.compile("|".join(_COMPLEX_PATTERNS))


@dataclass
class RouterDecision:
    mode: str               # advanced | agentic
    reason: str


class AdaptiveRouter:
    """判定 RAG 模式：默认 advanced，复杂查询或低置信时升级 agentic。"""

    def __init__(self, low_conf_thresh: float = 0.4) -> None:
        self.low_conf_thresh = low_conf_thresh

    def decide(
        self,
        query: Query,
        first_pass_results: list[RetrievalResult] | None,
    ) -> RouterDecision:
        # 显式指定
        if query.mode in {"advanced", "agentic"}:
            return RouterDecision(mode=query.mode, reason="explicit")
        if query.mode != "auto":
            return RouterDecision(mode=query.mode, reason="explicit")

        # 复杂查询特征
        if _COMPLEX_RE.search(query.query):
            return RouterDecision(mode="agentic", reason="complex_query_pattern")

        # 首次检索置信低
        if first_pass_results is not None:
            top_score = max((r.score for r in first_pass_results), default=0.0)
            if top_score < self.low_conf_thresh:
                return RouterDecision(mode="agentic", reason="low_first_pass_confidence")

        return RouterDecision(mode="advanced", reason="default")
