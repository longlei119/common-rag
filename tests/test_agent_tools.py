"""agents/tools 测试：Tool 接口 + 各工具行为。"""

from __future__ import annotations

import pytest

from standard_rag.agents.tools.base import Tool, ToolResult
from standard_rag.agents.tools.calculator import CalculatorTool
from standard_rag.agents.tools.retrieve import RetrieveTool
from standard_rag.agents.tools.sub_query import SubQueryTool


def test_tool_protocol():
    """所有工具实现 Tool 接口（name + run）。"""
    calc = CalculatorTool()
    assert isinstance(calc, Tool)
    assert calc.name == "calculator"


def test_calculator_basic_arithmetic():
    """CalculatorTool 能做简单算术。"""
    calc = CalculatorTool()
    r = calc.run(expression="3 + 4 * 2")
    assert isinstance(r, ToolResult)
    assert r.tool == "calculator"
    assert "11" in r.detail


def test_calculator_invalid_expression():
    """非法表达式不崩溃，返回错误。"""
    calc = CalculatorTool()
    r = calc.run(expression="1 / 0")
    assert r.tool == "calculator"
    assert "error" in r.detail.lower() or "错误" in r.detail


def test_retrieve_tool_calls_retriever():
    """RetrieveTool 调用 retriever.retrieve 并返回 ToolResult。"""

    class _FakeRetriever:
        def __init__(self):
            self.calls = 0
        def retrieve(self, query):
            self.calls += 1
            from standard_rag.core.types import Chunk, RetrievalResult
            return [RetrievalResult(chunk=Chunk(
                chunk_id="c1", doc_id="d1", tenant_id="t1", content="RAG"), score=0.9)]

    fake = _FakeRetriever()
    tool = RetrieveTool(retriever=fake)
    from standard_rag.core.types import Query
    r = tool.run(query=Query(query="什么是 RAG", tenant_id="t1"))
    assert isinstance(r, ToolResult)
    assert r.tool == "retrieve"
    assert len(r.results) == 1
    assert fake.calls == 1


def test_sub_query_tool_parallel_retrieve():
    """SubQueryTool 对多个子查询并行检索，合并去重。"""

    class _FakeRetriever:
        def retrieve(self, query):
            from standard_rag.core.types import Chunk, RetrievalResult
            # 不同 query 返回不同 chunk
            return [RetrievalResult(chunk=Chunk(
                chunk_id=f"c_{query}", doc_id="d1", tenant_id="t1", content=query), score=0.8)]

    tool = SubQueryTool(retriever=_FakeRetriever())
    from standard_rag.core.types import Query
    r = tool.run(
        query=Query(query="对比 A B 营收", tenant_id="t1"),
        sub_queries=["A 营收", "B 营收"],
    )
    assert r.tool == "sub_query"
    assert len(r.results) == 2  # 两个子查询各返回 1 条，去重后 2 条


def test_web_search_tool_is_stub():
    """WebSearchTool 是 v2 预留，调用应抛 NotImplementedError。"""
    from standard_rag.agents.tools.web_search import WebSearchTool
    tool = WebSearchTool()
    from standard_rag.core.types import Query
    with pytest.raises(NotImplementedError, match="v2"):
        tool.run(query=Query(query="x", tenant_id="t1"))


def test_sql_tool_is_stub():
    """SqlTool 是 v2 预留。"""
    from standard_rag.agents.tools.sql import SqlTool
    tool = SqlTool()
    from standard_rag.core.types import Query
    with pytest.raises(NotImplementedError, match="v2"):
        tool.run(query=Query(query="x", tenant_id="t1"))
