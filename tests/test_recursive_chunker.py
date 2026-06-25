"""递归切分器契约测试。

TDD：先写失败测试，再实现 RecursiveChunker 让其通过。
"""

from __future__ import annotations

import pytest

from standard_rag.core.types import Document
from standard_rag.chunkers.recursive import RecursiveChunker


def _doc(text: str, mime: str = "text/plain") -> Document:
    return Document(
        doc_id="d1",
        source="inline",
        mime=mime,
        content=text,
        tenant_id="t1",
        access_groups=["g1"],
    )


def test_chunker_has_name():
    chunker = RecursiveChunker(chunk_size=512, overlap=64)
    assert chunker.name() == "recursive"


def test_short_doc_returns_single_chunk():
    chunker = RecursiveChunker(chunk_size=512, overlap=64)
    doc = _doc("这是一段短文本，不需要切分。")
    chunks = chunker.chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].content == "这是一段短文本，不需要切分。"
    assert chunks[0].doc_id == "d1"
    assert chunks[0].tenant_id == "t1"
    assert chunks[0].access_groups == ["g1"]


def test_chunks_cover_full_content_without_loss():
    chunker = RecursiveChunker(chunk_size=100, overlap=0)
    text = "段落一。" * 60 + "段落二。" * 60
    doc = _doc(text)
    chunks = chunker.chunk(doc)
    # 拼接（去 overlap）应能还原全文（空白可不同）
    joined = "".join(c.content for c in chunks)
    joined_clean = "".join(joined.split())
    text_clean = "".join(text.split())
    assert joined_clean == text_clean, "切分后内容必须完整覆盖原文"


def test_chunk_token_count_respects_limit():
    chunker = RecursiveChunker(chunk_size=100, overlap=0)
    text = "段落一。" * 200
    doc = _doc(text)
    chunks = chunker.chunk(doc)
    for c in chunks:
        assert c.tokens > 0
        # 估算：token 数不应显著超过 chunk_size（中文 1 字 ≈ 1-2 token）
        assert c.tokens <= chunker.chunk_size * 2


def test_chunk_ids_unique_and_sequential():
    chunker = RecursiveChunker(chunk_size=100, overlap=0)
    doc = _doc("内容。" * 200)
    chunks = chunker.chunk(doc)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id 必须唯一"
    # 排序后应为 d1#001, d1#002, ...
    assert ids == sorted(ids)


def test_chunk_carries_doc_metadata():
    chunker = RecursiveChunker(chunk_size=512, overlap=64)
    doc = _doc("测试内容。", mime="text/markdown")
    doc.meta["kb_id"] = "kb_1"
    chunks = chunker.chunk(doc)
    assert chunks[0].doc_id == doc.doc_id
    assert chunks[0].tenant_id == doc.tenant_id
    assert chunks[0].access_groups == doc.access_groups


def test_overlap_produces_overlapping_content():
    chunker = RecursiveChunker(chunk_size=80, overlap=20)
    text = "这是一段用于测试重叠切分的中文文本，包含足够多的字符以触发多次切分。" * 4
    doc = _doc(text)
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 2
    # overlap=20 时，第二块开头应等于第一块尾部最后 20 字符
    a, b = chunks[0].content, chunks[1].content
    assert b.startswith(a[-20:]), "overlap 应使下一块开头复用上一块尾部"


def test_markdown_section_path_tracked():
    """Markdown 文本应保留标题作为 section（递归切分器的最小职责：仅按分隔符切，
    section 由 structural chunker 负责；此处只验证 section 字段可为 None）。"""
    chunker = RecursiveChunker(chunk_size=512, overlap=64)
    doc = _doc("# 标题\n正文内容。", mime="text/markdown")
    chunks = chunker.chunk(doc)
    assert chunks[0].section is None  # 递归切分器不解析标题
