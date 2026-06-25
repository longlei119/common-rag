"""Answerer 与 StubLLM 测试。"""

from __future__ import annotations

from standard_rag.core.types import Chunk, Query, RetrievalResult
from standard_rag.generation.answerer import Answerer, build_context
from standard_rag.llm.stub import StubLLM


def _result(i: int, content: str) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(chunk_id=f"d1#{i:04d}", doc_id="d1", tenant_id="t1",
                    content=content, tokens=len(content)),
        score=0.9,
    )


def test_build_context_formats_chunks():
    results = [_result(1, "RAG 是检索增强生成。"), _result(2, "Milvus 是向量库。")]
    ctx = build_context(results)
    assert "[1]" in ctx and "RAG 是检索增强生成" in ctx
    assert "[2]" in ctx and "Milvus 是向量库" in ctx


def test_build_context_empty():
    assert build_context([]) == "(无相关上下文)"


def test_build_context_limits_chunks():
    results = [_result(i, f"内容{i}") for i in range(10)]
    ctx = build_context(results, max_chunks=3)
    assert "[1]" in ctx and "[3]" in ctx
    assert "[4]" not in ctx


def test_answerer_uses_llm():
    llm = StubLLM()
    a = Answerer(llm)
    results = [_result(1, "RAG 检索增强生成")]
    ans = a.answer(Query(query="什么是 RAG?", tenant_id="t1"), results)
    assert ans.startswith("[stub answer]")
    assert "RAG" in ans


def test_answerer_no_results_still_answers():
    llm = StubLLM()
    a = Answerer(llm)
    ans = a.answer(Query(query="x", tenant_id="t1"), [])
    assert "[stub answer]" in ans
    assert "无相关上下文" in ans
