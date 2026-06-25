"""PDF / Office / Code loader 测试。

为避免重型依赖，PDF/Office/Code loader 采用可选依赖：
- PDF：PyMuPDF（fitz）
- Word：python-docx
- Excel：openpyxl
- PPT：python-pptx
- Code：纯正则（无 tree-sitter 依赖）

未安装依赖时测试 skip。
"""

from __future__ import annotations

import os
import tempfile

import pytest


def _write_tmp(name: str, content: bytes | str) -> str:
    d = tempfile.mkdtemp()
    p = os.path.join(d, name)
    if isinstance(content, bytes):
        with open(p, "wb") as f:
            f.write(content)
    else:
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
    return p


# ---- Code loader ----

def test_code_loader_python():
    from standard_rag.loaders.code import CodeLoader
    src = _write_tmp("service.py", "class UserService:\n    def login(self, u, p):\n        return True\n")
    doc = CodeLoader().load(src, tenant_id="t1")
    assert doc.mime == "text/x-python"
    assert "UserService" in doc.content
    assert doc.meta.get("language") == "python"


def test_code_loader_detects_language_by_ext():
    from standard_rag.loaders.code import CodeLoader
    cases = {"a.py": "python", "b.js": "javascript", "c.ts": "typescript",
             "d.java": "java", "e.go": "go", "f.rs": "rust"}
    for name, lang in cases.items():
        p = _write_tmp(name, "x = 1\n")
        doc = CodeLoader().load(p)
        assert doc.meta["language"] == lang, f"{name} → {doc.meta.get('language')}"


# ---- Code AST chunker ----

def test_code_chunker_splits_by_function():
    from standard_rag.chunkers.code import CodeChunker
    from standard_rag.core.types import Document
    src = (
        "import os\n\n"
        "class UserService:\n"
        "    def login(self, u):\n"
        "        return token\n\n"
        "    def logout(self, t):\n"
        "        return True\n\n"
        "def helper():\n"
        "    pass\n"
    )
    doc = Document(doc_id="d1", source="service.py", mime="text/x-python",
                   content=src, tenant_id="t1")
    chunks = CodeChunker().chunk(doc)
    # 应至少切出 imports / class / 2 个方法 / helper
    assert len(chunks) >= 3
    sections = [c.section for c in chunks if c.section]
    assert any("UserService" in s for s in sections)
    assert any("login" in s for s in sections)


def test_code_chunker_preserves_imports():
    from standard_rag.chunkers.code import CodeChunker
    from standard_rag.core.types import Document
    src = "import os\nimport sys\n\ndef foo():\n    pass\n"
    doc = Document(doc_id="d1", source="a.py", mime="text/x-python",
                   content=src, tenant_id="t1")
    chunks = CodeChunker().chunk(doc)
    import_chunk = next((c for c in chunks if "import" in (c.section or "")), None)
    assert import_chunk is not None
    assert "import os" in import_chunk.content


# ---- PDF loader ----

def test_pdf_loader_text_extraction():
    pytest.importorskip("fitz")  # PyMuPDF
    from standard_rag.loaders.pdf import PdfLoader
    import fitz
    # 构造一个最小 PDF
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Hello RAG world")
    p = _write_tmp("test.pdf", doc.tobytes())
    doc.close()
    loaded = PdfLoader().load(p, tenant_id="t1")
    assert loaded.mime == "application/pdf"
    assert "Hello" in loaded.content or "RAG" in loaded.content


# ---- Word loader ----

def test_word_loader_extracts_text():
    pytest.importorskip("docx")
    from standard_rag.loaders.office import WordLoader
    from docx import Document as DocxDocument
    d = DocxDocument()
    d.add_heading("标题", level=1)
    d.add_paragraph("正文内容")
    p = _write_tmp("a.docx", "")
    d.save(p)
    loaded = WordLoader().load(p, tenant_id="t1")
    assert "正文内容" in loaded.content
    assert "标题" in loaded.content


# ---- Excel loader ----

def test_excel_loader_extracts_rows():
    pytest.importorskip("openpyxl")
    from standard_rag.loaders.office import ExcelLoader
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["产品", "营收"])
    ws.append(["电池", 100])
    p = _write_tmp("a.xlsx", "")
    wb.save(p)
    loaded = ExcelLoader().load(p, tenant_id="t1")
    assert "电池" in loaded.content
    assert "产品" in loaded.content


# ---- PPT loader ----

def test_ppt_loader_extracts_slides():
    pytest.importorskip("pptx")
    from standard_rag.loaders.office import PptLoader
    from pptx import Presentation
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "标题页"
    slide.placeholders[1].text = "副标题内容"
    p = _write_tmp("a.pptx", "")
    prs.save(p)
    loaded = PptLoader().load(p, tenant_id="t1")
    assert "标题页" in loaded.content


# ---- Loader router 扩展 ----

def test_router_routes_pdf_word_excel_ppt_code():
    from standard_rag.loaders.router import LoaderRouter
    r = LoaderRouter()
    assert r.select("a.pdf").supported_mimes() == {"application/pdf"}
    assert "wordprocessingml" in str(r.select("a.docx").supported_mimes())
    assert "spreadsheetml" in str(r.select("a.xlsx").supported_mimes())
    assert "presentationml" in str(r.select("a.pptx").supported_mimes())
    assert "python" in str(r.select("a.py").supported_mimes())
