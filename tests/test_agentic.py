"""Agentic RAG 组件测试：Grader / Router / ReAct / AgenticRAG。"""

from __future__ import annotations

import pytest

from standard_rag.agents.grader import Grader, GradeResult
from standard_rag.agents.router import AdaptiveRouter, RouterDecision
from standard_rag.core.types import Chunk, Query, RetrievalResult


def _result(doc_id: str, content: str, score: float = 0.9) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(chunk_id=f"{doc_id}#1", doc_id=doc_id, tenant_id="t1",
                    content=content, tokens=len(content)),
        score=score,
    )


# ---- Grader ----

def test_grader_returns_relevant_for_high_overlap():
    g = Grader()
    r = g.grade(query="什么是 RAG?", results=[_result("d1", "RAG 是检索增强生成")])
    assert r.label == "relevant"
    assert 0.0 <= r.score <= 1.0


def test_grader_returns_irrelevant_for_no_overlap():
    g = Grader()
    r = g.grade(query="今日天气", results=[_result("d1", "苹果香蕉橘子葡萄")])
    assert r.label == "irrelevant"


def test_grader_empty_results_is_irrelevant():
    g = Grader()
    r = g.grade(query="x", results=[])
    assert r.label == "irrelevant"
    assert r.score == 0.0


def test_grader_best_score_across_results():
    g = Grader()
    results = [
        _result("d1", "无关内容"),
        _result("d2", "RAG 检索增强生成"),
    ]
    r = g.grade(query="什么是 RAG?", results=results)
    assert r.label == "relevant"


# ---- AdaptiveRouter ----

def test_router_short_simple_query_stays_advanced():
    router = AdaptiveRouter()
    q = Query(query="合同第12条", tenant_id="t1")
    decision = router.decide(query=q, first_pass_results=None)
    assert decision.mode == "advanced"


def test_router_multi_hop_query_upgrades():
    router = AdaptiveRouter()
    q = Query(query="对比 A 与 B 三年营收变化", tenant_id="t1")
    decision = router.decide(query=q, first_pass_results=None)
    assert decision.mode == "agentic"


def test_router_low_confidence_first_pass_upgrades():
    router = AdaptiveRouter()
    q = Query(query="供应商", tenant_id="t1")
    # 首次检索结果置信低
    low_conf = [
        RetrievalResult(
            chunk=Chunk(chunk_id="d1#1", doc_id="d1", tenant_id="t1",
                        content="无关", tokens=2),
            score=0.3,
        )
    ]
    decision = router.decide(query=q, first_pass_results=low_conf)
    assert decision.mode == "agentic"


def test_router_explicit_mode_forced():
    router = AdaptiveRouter()
    q = Query(query="对比 A 与 B", tenant_id="t1", mode="advanced")
    decision = router.decide(query=q, first_pass_results=None)
    assert decision.mode == "advanced"


# ---- ReAct Agent ----

def test_react_agent_retrieves_and_answers():
    from standard_rag.agents.react import ReActAgent, AgentState
    from standard_rag.llm.stub import StubLLM
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store

    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    retriever = HybridRetriever(emb, vs, bm)
    # 灌库
    from standard_rag.core.types import Document
    from standard_rag.ingest.pipeline import IngestPipeline
    pipe = IngestPipeline(emb, vs, bm)
    pipe.ingest_document(Document(
        doc_id="d1", source="x", mime="text/plain",
        content="RAG 是检索增强生成", tenant_id="t1",
    ))

    agent = ReActAgent(
        retriever=retriever, llm=StubLLM(), grader=Grader(),
        max_steps=3, conf_thresh=0.3,
    )
    state = agent.run(Query(query="什么是 RAG?", tenant_id="t1"))
    assert state.answer is not None
    assert len(state.steps) >= 1
    assert state.confidence >= 0.0


def test_react_agent_stops_on_confidence():
    from standard_rag.agents.react import ReActAgent
    from standard_rag.llm.stub import StubLLM
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store

    emb = HashingEmbedder(dim=64)
    retriever = HybridRetriever(emb, InMemoryVectorStore(), InMemoryBM25Store())
    agent = ReActAgent(
        retriever=retriever, llm=StubLLM(), grader=Grader(),
        max_steps=5, conf_thresh=0.0,  # 立即满足
    )
    state = agent.run(Query(query="x", tenant_id="t1"))
    # 置信阈值 0 → 第一步就应停止
    assert len(state.steps) <= 2


# ---- AgenticRAG 编排 ----

def test_agentic_rag_end_to_end():
    from standard_rag.agents.agentic import AgenticRAG
    from standard_rag.llm.stub import StubLLM
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
    from standard_rag.ingest.pipeline import IngestPipeline
    from standard_rag.core.types import Document

    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    retriever = HybridRetriever(emb, vs, bm)
    pipe = IngestPipeline(emb, vs, bm)
    pipe.ingest_document(Document(
        doc_id="d1", source="x", mime="text/plain",
        content="RAG 检索增强生成 LlamaIndex", tenant_id="t1",
    ))

    agentic = AgenticRAG(
        retriever=retriever, llm=StubLLM(),
        max_steps=3, conf_thresh=0.3,
    )
    result = agentic.run(Query(query="什么是 RAG?", tenant_id="t1", mode="auto"))
    assert result.answer
    assert result.mode in {"advanced", "agentic"}
    assert result.trace  # 含执行轨迹


def test_agentic_rag_forced_advanced():
    from standard_rag.agents.agentic import AgenticRAG
    from standard_rag.llm.stub import StubLLM
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store

    emb = HashingEmbedder(dim=64)
    retriever = HybridRetriever(emb, InMemoryVectorStore(), InMemoryBM25Store())
    agentic = AgenticRAG(retriever=retriever, llm=StubLLM())
    result = agentic.run(Query(query="x", tenant_id="t1", mode="advanced"))
    assert result.mode == "advanced"
