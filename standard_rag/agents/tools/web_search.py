"""WebSearchTool：v2 预留占位。"""

from __future__ import annotations

from typing import Any

from standard_rag.agents.tools.base import Tool, ToolResult


class WebSearchTool(Tool):
    """联网检索工具（v2 待实现）。"""

    @property
    def name(self) -> str:
        return "web_search"

    def run(self, **kwargs: Any) -> ToolResult:
        raise NotImplementedError(
            "v2: WebSearchTool 尚未实现，将在 v2 接入 Tavily/Serper/Bing API"
        )
