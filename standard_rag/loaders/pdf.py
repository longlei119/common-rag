"""PDF loader：基于 PyMuPDF（fitz），可选依赖。"""

from __future__ import annotations

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id


class PdfLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return {"application/pdf"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        try:
            import fitz  # PyMuPDF
        except ImportError as e:
            raise ImportError("PdfLoader 需要 PyMuPDF：pip install pymupdf") from e
        text_parts: list[str] = []
        with fitz.open(source) as doc:
            for i, page in enumerate(doc, start=1):
                t = page.get_text("text") or ""
                if t.strip():
                    text_parts.append(f"--- Page {i} ---\n{t}")
        content = "\n\n".join(text_parts)
        return Document(
            doc_id=_gen_doc_id(source, content),
            source=source, mime="application/pdf",
            content=content,
            meta={"ext": "pdf", "pages": len(text_parts)},
            tenant_id=tenant_id, access_groups=list(access_groups or []),
        )
