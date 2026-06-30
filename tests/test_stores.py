"""内存向量库与 BM25 测试。"""

from __future__ import annotations

import pytest

from standard_rag.core.types import Chunk
from standard_rag.stores.vector.inmemory import InMemoryVectorStore
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store


def _chunk(i: int, content: str, doc_id: str = "d1") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{i:04d}", doc_id=doc_id, tenant_id="t1",
        content=content, tokens=len(content), access_groups=["g1"],
    )


# ---- InMemoryVectorStore ----

def test_vector_store_upsert_and_search():
    vs = InMemoryVectorStore()
    chunks = [_chunk(1, "苹果"), _chunk(2, "香蕉"), _chunk(3, "电脑")]
    vecs = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]
    vs.upsert(chunks, vecs)
    hits = vs.search([1.0, 0.0], top_k=2)
    assert len(hits) == 2
    assert hits[0][0].chunk_id == "d1#0001"
    assert hits[0][1] > hits[1][1]


def test_vector_store_delete_by_doc():
    vs = InMemoryVectorStore()
    vs.upsert([_chunk(1, "a"), _chunk(2, "b")], [[1.0], [0.0]])
    n = vs.delete_by_doc("d1")
    assert n == 2
    assert vs.search([1.0], top_k=5) == []


def test_vector_store_filters_by_tenant():
    vs = InMemoryVectorStore()
    c1 = _chunk(1, "x", "d1")
    c1.tenant_id = "t1"
    c2 = _chunk(2, "y", "d2")
    c2.tenant_id = "t2"
    vs.upsert([c1, c2], [[1.0], [1.0]])
    hits = vs.search([1.0], top_k=5, filters={"tenant_id": "t1"})
    assert len(hits) == 1
    assert hits[0][0].tenant_id == "t1"


def test_vector_store_upsert_overwrites_same_chunk_id():
    vs = InMemoryVectorStore()
    vs.upsert([_chunk(1, "old")], [[1.0, 0.0]])
    vs.upsert([_chunk(1, "new")], [[0.0, 1.0]])
    hits = vs.search([0.0, 1.0], top_k=5)
    assert len(hits) == 1
    assert hits[0][0].content == "new"


# ---- InMemoryBM25Store ----

def test_bm25_upsert_and_search():
    bm = InMemoryBM25Store()
    bm.upsert([_chunk(1, "RAG 检索增强生成"), _chunk(2, "向量数据库 Milvus"), _chunk(3, "RAG 与 agent")])
    hits = bm.search("RAG 检索", top_k=3)
    assert len(hits) >= 1
    # 含 "RAG" 的 chunk 应排前
    top_contents = [c.content for c, _ in hits]
    assert any("RAG" in c for c in top_contents)


def test_bm25_delete_by_doc():
    bm = InMemoryBM25Store()
    bm.upsert([_chunk(1, "a b c"), _chunk(2, "a b d")])
    n = bm.delete_by_doc("d1")
    assert n == 2
    assert bm.search("a", top_k=5) == []


def test_bm25_filters_by_tenant():
    bm = InMemoryBM25Store()
    c1 = _chunk(1, "apple banana", "d1")
    c2 = _chunk(2, "apple orange", "d2")
    c2.tenant_id = "t2"
    bm.upsert([c1, c2])
    hits = bm.search("apple", top_k=5, filters={"tenant_id": "t1"})
    assert len(hits) == 1
    assert hits[0][0].tenant_id == "t1"


def test_bm25_indexes_section_and_file_name_without_polluting_content():
    bm = InMemoryBM25Store()
    chunk = _chunk(1, "无大束水流直接冲刷防火墙")
    chunk.section = "1 简介 / 1.2 评价指标"
    chunk.meta["file_name"] = "整车涉水分析规范.docx"

    bm.upsert([chunk])

    hits = bm.search("整车涉水分析规范 简介 评价指标", top_k=5)
    assert len(hits) == 1
    assert hits[0][0].chunk_id == chunk.chunk_id
    assert hits[0][0].content == "无大束水流直接冲刷防火墙"
