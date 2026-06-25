"""RetrieveTool：封装 HybridRetriever，作为 Agent 工具暴露。"""

from __future__ import annotations

from typing import Any

from standard_rag.agents.tools.base import Tool, ToolResult
from standard_rag.core.types import Query
from standard_rag.retrieval.hybrid import HybridRetriever


class RetrieveTool(Tool):
    """对 HybridRetriever 的薄封装，便于 ReAct agent 当工具调用。"""

    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    @property
    def name(self) -> str:
        return "retrieve"

    def run(self, query: Query | None = None, **kwargs: Any) -> ToolResult:
        if query is None:
            return ToolResult(tool=self.name, detail="error: 缺少 query 参数")
        try:
            results = self.retriever.retrieve(query)
        except Exception as e:
            return ToolResult(
                tool=self.name,
                detail=f"error: 检索失败: {type(e).__name__}: {e}",
            )
        return ToolResult(
            tool=self.name,
            detail=f"命中 {len(results)} 条 (top_k={query.top_k})",
            results=results,
        )
