"""Chunker router tests."""

from __future__ import annotations

from standard_rag.chunkers.router import ChunkerRouter
from standard_rag.core.types import Document


def _doc(mime: str, source: str = "x") -> Document:
    return Document(doc_id="d1", source=source, mime=mime, content="# T\nbody", tenant_id="t1")


def test_markdown_uses_structural():
    r = ChunkerRouter()
    assert r.select(_doc("text/markdown")).name() == "structural"


def test_html_uses_structural():
    r = ChunkerRouter()
    assert r.select(_doc("text/html")).name() == "structural"


def test_word_docx_uses_structural():
    r = ChunkerRouter()
    doc = Document(
        doc_id="d4",
        source="manual.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        content="# 1 Intro\nbody\n## 1.1 Detail\nmore",
        tenant_id="t1",
    )

    assert r.select(doc).name() == "structural"
    assert r.describe(doc) == "结构感知（Word标题树）,chunk_size=512,overlap=64,fallback=递归分块"


def test_plain_text_uses_recursive():
    r = ChunkerRouter()
    assert r.select(_doc("text/plain")).name() == "recursive"


def test_describe_records_selected_strategy():
    r = ChunkerRouter(chunk_size=800, overlap=100)
    markdown = _doc("text/markdown", source="spec.md")
    code = Document(
        doc_id="d2", source="app.py", mime="text/x-python",
        content="def main():\n    return 1\n", meta={"language": "python"}, tenant_id="t1",
    )
    long_doc = Document(
        doc_id="d3", source="manual.txt", mime="text/plain",
        content="a" * 100_001, tenant_id="t1",
    )

    assert r.describe(markdown) == "结构感知（标题树）,chunk_size=800,overlap=100,fallback=递归分块"
    assert r.describe(code) == "代码 AST 分块,chunk_size=800,overlap=0"
    assert r.describe(long_doc) == "父子层级分块,parent_size=1600,child_size=800,child_overlap=32"


def test_extension_markdown_routes_to_structural():
    r = ChunkerRouter()
    doc = Document(doc_id="d", source="spec.md", mime="", content="# h\nb", tenant_id="t")
    assert r.select(doc).name() == "structural"


def test_structural_records_section_path():
    r = ChunkerRouter()
    doc = Document(
        doc_id="d", source="spec.md", mime="text/markdown",
        content="# Overview\nintro\n## Architecture\ndetails",
        tenant_id="t",
    )
    chunks = r.chunk(doc)
    assert len(chunks) >= 1
    sections = [c.section for c in chunks if c.section]
    assert any("Overview" in (s or "") or "Architecture" in (s or "") for s in sections)


def test_structural_splits_numbered_headings_without_markdown_marker():
    r = ChunkerRouter(chunk_size=800, overlap=100)
    doc = Document(
        doc_id="d",
        source="manual.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        content=(
            "# 3 前处理及网格\n"
            "## 3.1 计算模型前处理\n"
            "几何清理\n"
            "3.2 面网格\n"
            "面网格划分和检查\n"
            "## 3.3 体网格生成\n"
            "体网格划分"
        ),
        tenant_id="t",
    )

    chunks = r.chunk(doc)
    sections = [c.section for c in chunks]

    assert "3 前处理及网格 / 3.1 计算模型前处理" in sections
    assert "3 前处理及网格 / 3.2 面网格" in sections
    assert "3 前处理及网格 / 3.3 体网格生成" in sections
