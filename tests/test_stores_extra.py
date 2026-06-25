"""stores 扩展测试：chroma 懒加载 + meta(SQLite) 完整实现。"""

from __future__ import annotations

import pytest

from standard_rag.core.types import Chunk, Document
from standard_rag.stores.meta.sqlite import SQLiteMetaStore


def _chunk(doc_id: str, cid: str, content: str = "hello", tenant: str = "t1") -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id=doc_id, tenant_id=tenant, content=content,
        access_groups=["g1"], section="s1", tokens=10,
    )


def test_chroma_lazy_import_error():
    """chroma 未安装时应抛清晰错误。"""
    try:
        import chromadb  # noqa: F401
        pytest.skip("chromadb 已安装，跳过降级测试")
    except ImportError:
        from standard_rag.stores.vector.chroma import ChromaVectorStore
        with pytest.raises(ImportError, match="chromadb"):
            ChromaVectorStore(collection_name="test")


def test_meta_store_crud(tmp_path):
    """SQLite 元数据存储：文档/chunk 的增删查。"""
    store = SQLiteMetaStore(path=str(tmp_path / "meta.db"))

    # 写入文档元数据
    doc = Document(
        doc_id="doc_1", source="a.md", mime="text/markdown",
        content="hello", tenant_id="t1", access_groups=["g1"],
    )
    doc.meta["kb_id"] = "kb_1"
    store.upsert_doc(doc)
    store.upsert_doc(doc)  # 幂等

    # 写入 chunk 元数据
    chunks = [
        _chunk("doc_1", "c1", "chunk one"),
        _chunk("doc_1", "c2", "chunk two"),
    ]
    store.upsert_chunks(chunks)

    # 查文档
    d = store.get_doc("doc_1")
    assert d is not None
    assert d["doc_id"] == "doc_1"
    assert d["tenant_id"] == "t1"
    assert d["source"] == "a.md"

    # 列文档
    docs = store.list_docs(tenant_id="t1")
    assert len(docs) == 1
    docs_all = store.list_docs()
    assert len(docs_all) == 1

    # 列 chunk
    cs = store.list_chunks(doc_id="doc_1")
    assert len(cs) == 2

    # 删文档（级联删 chunk）
    n = store.delete_doc("doc_1")
    assert n >= 1
    assert store.get_doc("doc_1") is None
    assert store.list_chunks(doc_id="doc_1") == []


def test_meta_store_tenant_isolation(tmp_path):
    """租户隔离：list_docs 按 tenant 过滤。"""
    store = SQLiteMetaStore(path=str(tmp_path / "meta.db"))
    d1 = Document(doc_id="d_a", source="a", mime="text/plain", content="x", tenant_id="t_a")
    d2 = Document(doc_id="d_b", source="b", mime="text/plain", content="x", tenant_id="t_b")
    store.upsert_doc(d1)
    store.upsert_doc(d2)
    assert len(store.list_docs(tenant_id="t_a")) == 1
    assert len(store.list_docs(tenant_id="t_b")) == 1
    assert len(store.list_docs()) == 2
