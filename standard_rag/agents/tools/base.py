"""Tool 基类与 ToolResult 数据结构。

设计文档 §4 第 118 行。所有工具实现统一接口：name + run(**kwargs) -> ToolResult。
ToolResult.results 携带检索结果（仅 retrieve/sub_query 工具会填充）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from standard_rag.core.types import RetrievalResult


@dataclass
class ToolResult:
    """工具执行结果。"""
    tool: str
    detail: str
    results: list[RetrievalResult] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    """工具接口：name + run。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名（唯一标识，用于 trace 与 prompt）。"""

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """执行工具，返回 ToolResult。"""
