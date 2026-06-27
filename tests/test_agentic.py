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


def test_grader_matches_chinese_entity_inside_question():
    g = Grader()
    r = g.grade(
        query="邓紫棋是谁",
        results=[_result("d1", "邓紫棋（G.E.M.），中国香港著名年轻唱作歌手。")],
    )
    assert r.label == "relevant"
    assert r.score > 0.0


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


# ---- Corrective RAG 三态分支（§9.3）----

def _build_react_retriever(docs: dict[str, str]):
    """构造一个灌好 docs 的 HybridRetriever。"""
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
    from standard_rag.core.types import Document
    from standard_rag.ingest.pipeline import IngestPipeline

    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    retriever = HybridRetriever(emb, vs, bm)
    pipe = IngestPipeline(emb, vs, bm)
    for did, text in docs.items():
        pipe.ingest_document(Document(
            doc_id=did, source=f"x://{did}", mime="text/plain",
            content=text, tenant_id="t1",
        ))
    return retriever


def test_corrective_relevant_branch_generates_immediately():
    """grader=relevant → 直接 generate，不重检索。"""
    from standard_rag.agents.react import ReActAgent
    from standard_rag.llm.stub import StubLLM

    retriever = _build_react_retriever({"d1": "RAG 检索增强生成 检索 增强 生成"})
    agent = ReActAgent(
        retriever=retriever, llm=StubLLM(), grader=Grader(),
        max_steps=3, conf_thresh=0.3,
    )
    state = agent.run(Query(query="RAG 检索 增强 生成", tenant_id="t1"))
    # 应有 retrieve + generate 两步，无 rewrite
    actions = [s.action for s in state.steps]
    assert "generate" in actions
    assert "rewrite" not in actions
    assert state.answer is not None


def test_corrective_ambiguous_branch_triggers_rewrite():
    """grader=ambiguous → 改写 query 重检索，trace 含 rewrite 步骤。"""
    from standard_rag.agents.react import ReActAgent
    from standard_rag.llm.stub import StubLLM

    # 灌入弱相关文档，使首轮 grader 给 ambiguous（score 在 0.1~0.3 之间）
    retriever = _build_react_retriever({"d1": "检索 文档 基础概念"})
    agent = ReActAgent(
        retriever=retriever, llm=StubLLM(), grader=Grader(),
        max_steps=3, conf_thresh=0.5,  # 高阈值，迫使 ambiguous 时重试
    )
    state = agent.run(Query(query="RAG 检索 增强", tenant_id="t1"))
    actions = [s.action for s in state.steps]
    # 至少应有一次 retrieve；ambiguous 或 irrelevant（低相关）应触发 rewrite
    assert "retrieve" in actions
    # 若首检 grade 不是 relevant（构造下不会 relevant），应触发 rewrite
    has_relevant = any("relevant" in (s.detail or "") and "irrelevant" not in (s.detail or "")
                       for s in state.steps if s.action == "retrieve")
    if not has_relevant:
        assert "rewrite" in actions, f"应触发 rewrite，实际 actions={actions}"


def test_corrective_irrelevant_branch_refuses_or_upgrades():
    """grader=irrelevant → 不强行生成无依据答案；ReAct 应输出 refuse 信号。

    用一个返回固定文本的 FakeLLM，避免 StubLLM 回显 prompt 里的"不足以"
    字样造成测试假阳性。验证 state.refused 或 answer 含 ReAct 自身的拒绝标识。
    """
    from standard_rag.agents.react import ReActAgent
    from standard_rag.core.interfaces import LLM

    class FakeLLM(LLM):
        def generate(self, prompt: str, system: str | None = None) -> str:
            return "模型生成的答案"
        def name(self) -> str:
            return "fake"

    retriever = _build_react_retriever({"d1": "苹果 香蕉 橘子 葡萄 西瓜"})
    agent = ReActAgent(
        retriever=retriever, llm=FakeLLM(), grader=Grader(),
        max_steps=2, conf_thresh=0.5,
    )
    state = agent.run(Query(query="量子力学 波函数", tenant_id="t1"))
    # irrelevant 且重检仍 irrelevant → state.refused=True，answer 是拒绝话术
    assert getattr(state, "refused", False) is True
    assert state.answer is not None
    assert any(k in state.answer for k in ("无法", "不足以", "未找到", "no relevant", "irrelevant", "不能"))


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
