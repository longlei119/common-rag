"""IngestPipeline 测试。"""

from __future__ import annotations

import os
import tempfile

from standard_rag.core.types import Chunk, Document
from standard_rag.embedders.hashing import HashingEmbedder
from standard_rag.ingest.pipeline import IngestPipeline
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
from standard_rag.stores.vector.inmemory import InMemoryVectorStore


def _write_tmp(name: str, content: str) -> str:
    d = tempfile.mkdtemp()
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return p


def _build_pipeline():
    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    return IngestPipeline(embedder=emb, vector_store=vs, keyword_store=bm), vs, bm, emb


def test_ingest_markdown_produces_chunks():
    pipe, vs, bm, _ = _build_pipeline()
    p = _write_tmp("spec.md", "# 概述\nRAG 检索增强生成。\n## 架构\nLlamaIndex 薄封装。")
    result = pipe.ingest_source(p, tenant_id="t1", access_groups=["g1"], meta={"kb_id": "kb_1"})
    assert result.chunk_count > 0
    assert result.tenant_id == "t1"
    # 向量库与 BM25 都应有 chunks
    assert len(vs.search([0.0] * 64, top_k=10, filters={"tenant_id": "t1"})) > 0
    assert len(bm.search("RAG", top_k=10, filters={"tenant_id": "t1"})) > 0


def test_ingest_carries_meta_and_acl():
    pipe, vs, bm, _ = _build_pipeline()
    p = _write_tmp("a.md", "# T\n正文内容")
    pipe.ingest_source(p, tenant_id="t1", access_groups=["team_eng"], meta={"kb_id": "kb_x"})
    hits = vs.search([0.0] * 64, top_k=10, filters={"kb_id": "kb_x"})
    assert len(hits) > 0
    assert hits[0][0].meta.get("kb_id") == "kb_x"
    assert "team_eng" in hits[0][0].access_groups


def test_incremental_update_deletes_old_chunks():
    pipe, vs, bm, _ = _build_pipeline()
    p1 = _write_tmp("a.md", "# 旧内容\n旧文本旧文本旧文本")
    r1 = pipe.ingest_source(p1, tenant_id="t1")
    old_count = r1.chunk_count
    assert old_count > 0

    # 重新灌入新内容（同 source 产生新 doc_id，因 content 变了）
    # 这里手动用同 doc_id 模拟增量更新
    doc = Document(
        doc_id=r1.doc_id, source=p1, mime="text/markdown",
        content="# 新内容\n新文本新文本新文本", tenant_id="t1",
    )
    r2 = pipe.ingest_document(doc)
    # 旧 chunks 应被删除，新 chunks 入库
    assert r2.chunk_count > 0
    # 验证 vector_store 中该 doc_id 的 chunk 数 == r2.chunk_count
    all_hits = vs.search([0.0] * 64, top_k=100, filters={"doc_id": r1.doc_id})
    assert len(all_hits) == r2.chunk_count


def test_delete_doc_removes_from_both_stores():
    pipe, vs, bm, _ = _build_pipeline()
    p = _write_tmp("a.md", "# T\n内容内容内容")
    r = pipe.ingest_source(p, tenant_id="t1")
    n = pipe.delete_doc(r.doc_id)
    assert n > 0
    assert vs.search([0.0] * 64, top_k=10, filters={"doc_id": r.doc_id}) == []
    assert bm.search("内容", top_k=10) == []


def test_ingest_multiple_sources_isolated_by_tenant():
    pipe, vs, bm, _ = _build_pipeline()
    p1 = _write_tmp("a.md", "# A\n共享关键词 RAG")
    p2 = _write_tmp("b.md", "# B\n共享关键词 RAG")
    pipe.ingest_source(p1, tenant_id="t1")
    pipe.ingest_source(p2, tenant_id="t2")
    # t1 检索只返回 t1 的 chunks
    from standard_rag.core.types import Query
    from standard_rag.retrieval.hybrid import HybridRetriever
    retriever = HybridRetriever(pipe.embedder, pipe.vector_store, pipe.keyword_store)
    res = retriever.retrieve(Query(query="RAG", tenant_id="t1", top_k=10))
    assert all(r.chunk.tenant_id == "t1" for r in res)
