"""Chunker 路由测试。"""

from __future__ import annotations

from standard_rag.chunkers.router import ChunkerRouter
from standard_rag.core.types import Document


def _doc(mime: str, source: str = "x") -> Document:
    return Document(doc_id="d1", source=source, mime=mime, content="# T\n正文", tenant_id="t1")


def test_markdown_uses_structural():
    r = ChunkerRouter()
    assert r.select(_doc("text/markdown")).name() == "structural"


def test_html_uses_structural():
    r = ChunkerRouter()
    assert r.select(_doc("text/html")).name() == "structural"


def test_plain_text_uses_recursive():
    r = ChunkerRouter()
    assert r.select(_doc("text/plain")).name() == "recursive"


def test_extension_markdown_routes_to_structural():
    r = ChunkerRouter()
    doc = Document(doc_id="d", source="spec.md", mime="", content="# h\nb", tenant_id="t")
    assert r.select(doc).name() == "structural"


def test_structural_records_section_path():
    r = ChunkerRouter()
    doc = Document(
        doc_id="d", source="spec.md", mime="text/markdown",
        content="# 概述\n简介内容。\n## 架构\n架构说明。",
        tenant_id="t",
    )
    chunks = r.chunk(doc)
    assert len(chunks) >= 1
    sections = [c.section for c in chunks if c.section]
    # 至少有一个 section 含 "概述" 或 "架构"
    assert any("概述" in (s or "") or "架构" in (s or "") for s in sections)
