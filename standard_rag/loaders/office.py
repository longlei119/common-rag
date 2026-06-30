"""Office loader：Word/Excel/PPT，可选依赖（python-docx/openpyxl/python-pptx）。"""

from __future__ import annotations

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id


class WordLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        from docx import Document as DocxDocument
        d = DocxDocument(source)
        parts: list[str] = []
        for para in d.paragraphs:
            t = para.text.strip()
            if t:
                style = para.style.name if para.style else ""
                if _is_toc_style(style):
                    continue
                level = _heading_level(style)
                if level:
                    parts.append(f"{'#' * level} {t}")
                else:
                    parts.append(t)
        for table in d.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                parts.append(" | ".join(cells))
        content = "\n\n".join(parts)
        return Document(
            doc_id=_gen_doc_id(source, content), source=source,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            content=content, meta={"ext": "docx"},
            tenant_id=tenant_id, access_groups=list(access_groups or []),
        )


def _is_toc_style(style: str) -> bool:
    name = (style or "").strip().lower()
    return name == "toc heading" or name.startswith("toc ")


def _heading_level(style: str) -> int | None:
    name = (style or "").strip().lower()
    for prefix in ("heading", "标题"):
        if name.startswith(prefix):
            tail = name.replace(prefix, "", 1).strip()
            try:
                level = int(tail.split()[0])
            except (IndexError, ValueError):
                return 1
            return max(1, min(level, 6))
    return None


class ExcelLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        from openpyxl import load_workbook
        wb = load_workbook(source, read_only=True, data_only=True)
        parts: list[str] = []
        for ws in wb.worksheets:
            parts.append(f"## Sheet: {ws.title}")
            for row in ws.iter_rows(values_only=True):
                if any(c is not None for c in row):
                    parts.append(" | ".join("" if c is None else str(c) for c in row))
        wb.close()
        content = "\n\n".join(parts)
        return Document(
            doc_id=_gen_doc_id(source, content), source=source,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            content=content, meta={"ext": "xlsx"},
            tenant_id=tenant_id, access_groups=list(access_groups or []),
        )


class PptLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return {"application/vnd.openxmlformats-officedocument.presentationml.presentation"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        from pptx import Presentation
        prs = Presentation(source)
        parts: list[str] = []
        for i, slide in enumerate(prs.slides, start=1):
            parts.append(f"--- Slide {i} ---")
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        t = para.text.strip()
                        if t:
                            parts.append(t)
        content = "\n\n".join(parts)
        return Document(
            doc_id=_gen_doc_id(source, content), source=source,
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            content=content, meta={"ext": "pptx"},
            tenant_id=tenant_id, access_groups=list(access_groups or []),
        )
