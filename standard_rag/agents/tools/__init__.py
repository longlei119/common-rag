"""agents/tools 子包：可被 ReAct/AgenticRAG 调用的工具集合。

设计文档 §4 第 118 行。每个工具实现 Tool 接口，返回 ToolResult。
"""

from standard_rag.agents.tools.base import Tool, ToolResult
from standard_rag.agents.tools.calculator import CalculatorTool
from standard_rag.agents.tools.retrieve import RetrieveTool
from standard_rag.agents.tools.sub_query import SubQueryTool
from standard_rag.agents.tools.sql import SqlTool
from standard_rag.agents.tools.web_search import WebSearchTool

__all__ = [
    "Tool",
    "ToolResult",
    "CalculatorTool",
    "RetrieveTool",
    "SubQueryTool",
    "SqlTool",
    "WebSearchTool",
]
