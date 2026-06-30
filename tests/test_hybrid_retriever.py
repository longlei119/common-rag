"""混合检索 + RRF 融合 + MMR 测试。"""

from __future__ import annotations

import pytest

from standard_rag.core.types import Chunk, Query
from standard_rag.embedders.hashing import HashingEmbedder
from standard_rag.retrieval.hybrid import HybridRetriever
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
from standard_rag.stores.vector.inmemory import InMemoryVectorStore


def _chunk(i: int, content: str, doc_id: str = "d1") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{i:04d}", doc_id=doc_id, tenant_id="t1",
        content=content, tokens=len(content), access_groups=["g1"],
    )


def _build_retriever():
    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    return HybridRetriever(embedder=emb, vector_store=vs, keyword_store=bm), vs, bm, emb


def test_hybrid_retrieves_relevant_chunks():
    retriever, vs, bm, emb = _build_retriever()
    chunks = [
        _chunk(1, "RAG 检索增强生成 是一种结合检索与生成的范式"),
        _chunk(2, "向量数据库 Milvus 支持高维相似度搜索"),
        _chunk(3, "今日天气晴朗适合户外活动"),
    ]
    vs.upsert(chunks, emb.embed([c.content for c in chunks]))
    bm.upsert(chunks)
    results = retriever.retrieve(Query(query="RAG 检索", tenant_id="t1", top_k=2))
    assert len(results) == 2
    # 与 RAG 相关的 chunk 应在前
    assert "RAG" in results[0].chunk.content or "检索" in results[0].chunk.content


def test_metadata_boost_keeps_named_intro_sibling_before_same_doc_limit():
    retriever, vs, bm, emb = _build_retriever()
    retriever.max_per_doc = 2
    chunks = [
        _chunk(1, "本规范详细描述了整车涉水计算的分析需求、分析步骤、结果处理等。"),
        _chunk(2, "无大束水流直接冲刷防火墙，电路接口和插头无持续水流冲刷。"),
        _chunk(3, "整车涉水分析规范使用 HyperMesh 和 STAR-CCM+ 进行前处理。"),
    ]
    chunks[0].section = "1 简介 / 1.1 分析目的与内容"
    chunks[1].section = "1 简介 / 1.2 评价指标"
    chunks[2].section = "3 前处理及网格 / 3.1 计算模型前处理"
    for chunk in chunks:
        chunk.meta["file_name"] = "整车涉水分析规范.docx"

    vs.upsert(chunks, emb.embed([c.content for c in chunks]))
    bm.upsert(chunks)

    results = retriever.retrieve(Query(query="整车涉水分析规范的简介主要包含什么内容", tenant_id="t1", top_k=3))
    ids = [r.chunk.chunk_id for r in results]
    assert "d1#0002" in ids
    assert "d1#0003" not in ids
    assert results[ids.index("d1#0002")].scores["metadata"] > 0


def test_rrf_merges_bm25_and_dense():
    retriever, vs, bm, emb = _build_retriever()
    retriever.use_mmr = False  # 关闭 MMR，纯 RRF 验证融合
    chunks = [
        _chunk(1, "苹果公司发布新款 iPhone"),
        _chunk(2, "香蕉苹果奶昔制作方法"),
        _chunk(3, "iPhone 配置与价格"),
    ]
    vs.upsert(chunks, emb.embed([c.content for c in chunks]))
    bm.upsert(chunks)
    # 查 "iPhone" 应召回 1 和 3（两路都能命中）
    results = retriever.retrieve(Query(query="iPhone", tenant_id="t1", top_k=3))
    ids = {r.chunk.chunk_id for r in results}
    assert "d1#0001" in ids and "d1#0003" in ids


def test_scores_contain_bm25_and_dense():
    retriever, vs, bm, emb = _build_retriever()
    chunks = [_chunk(1, "苹果 香蕉"), _chunk(2, "电脑 手机")]
    vs.upsert(chunks, emb.embed([c.content for c in chunks]))
    bm.upsert(chunks)
    results = retriever.retrieve(Query(query="苹果", tenant_id="t1", top_k=2))
    assert results[0].scores  # 非空
    # 至少含 bm25 或 dense 之一
    assert "bm25" in results[0].scores or "dense" in results[0].scores


def test_tenant_isolation():
    retriever, vs, bm, emb = _build_retriever()
    c1 = _chunk(1, "公开内容 RAG")
    c2 = _chunk(2, "机密内容 RAG", "d2")
    c2.tenant_id = "t2"
    vs.upsert([c1, c2], emb.embed([c1.content, c2.content]))
    bm.upsert([c1, c2])
    results = retriever.retrieve(Query(query="RAG", tenant_id="t1", top_k=5))
    assert all(r.chunk.tenant_id == "t1" for r in results)


def test_empty_query_returns_empty():
    retriever, vs, bm, emb = _build_retriever()
    results = retriever.retrieve(Query(query="", tenant_id="t1", top_k=5))
    assert results == []


def test_rrf_k_parameter():
    """RRF k 影响 ranking 但不改变召回集。"""
    retriever, vs, bm, emb = _build_retriever()
    retriever.rrf_k = 1  # 极端小 k
    chunks = [_chunk(1, "RAG"), _chunk(2, "RAG 检索")]
    vs.upsert(chunks, emb.embed([c.content for c in chunks]))
    bm.upsert(chunks)
    results = retriever.retrieve(Query(query="RAG", tenant_id="t1", top_k=2))
    assert len(results) == 2


def test_small_top_k_still_uses_min_candidate_pool():
    retriever, vs, bm, emb = _build_retriever()
    chunks = [_chunk(i, f"RAG 检索 章节 {i}") for i in range(1, 6)]
    vs.upsert(chunks, emb.embed([c.content for c in chunks]))
    bm.upsert(chunks)

    retriever.retrieve(Query(query="RAG", tenant_id="t1", top_k=2))

    dense_step = next(s for s in retriever.last_trace.steps if s.step == "dense_search")
    assert dense_step.params["top_k"] == retriever.min_candidate_k
