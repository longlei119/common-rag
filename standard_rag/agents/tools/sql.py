"""SqlTool：v2 预留占位。"""

from __future__ import annotations

from typing import Any

from standard_rag.agents.tools.base import Tool, ToolResult


class SqlTool(Tool):
    """Text-to-SQL 查询工具（v2 待实现）。"""

    @property
    def name(self) -> str:
        return "sql"

    def run(self, **kwargs: Any) -> ToolResult:
        raise NotImplementedError(
            "v2: SqlTool 尚未实现，将在 v2 接入 Text-to-SQL 与结构化查询"
        )
