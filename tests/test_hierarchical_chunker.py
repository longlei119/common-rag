"""父子分块切分器测试。"""

from __future__ import annotations

from standard_rag.chunkers.hierarchical import HierarchicalChunker
from standard_rag.core.types import Document


def _doc(content: str, doc_id: str = "d1") -> Document:
    return Document(
        doc_id=doc_id, source="test.md", mime="text/markdown",
        content=content, tenant_id="t1",
    )


def test_parent_child_link():
    """子块的 parent_chunk_id 指向父块 chunk_id。"""
    text = "段落一 " * 200 + "\n\n" + "段落二 " * 200
    chunker = HierarchicalChunker(parent_size=100, child_size=30, child_overlap=10)
    chunks = chunker.chunk(_doc(text))
    parents = [c for c in chunks if c.parent_chunk_id is None]
    children = [c for c in chunks if c.parent_chunk_id is not None]
    assert len(parents) >= 1
    assert len(children) >= 1
    parent_ids = {p.chunk_id for p in parents}
    for c in children:
        assert c.parent_chunk_id in parent_ids


def test_child_within_parent():
    """子块内容必须是其父块内容的子串（回填时能找到上下文）。"""
    text = "A" * 80 + " B" * 80
    chunker = HierarchicalChunker(parent_size=100, child_size=30, child_overlap=10)
    chunks = chunker.chunk(_doc(text))
    parents = {c.chunk_id: c for c in chunks if c.parent_chunk_id is None}
    for c in chunks:
        if c.parent_chunk_id:
            parent = parents[c.parent_chunk_id]
            assert c.content in parent.content


def test_empty_doc():
    chunker = HierarchicalChunker()
    assert chunker.chunk(_doc("")) == []
