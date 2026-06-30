"""PDF loader based on PyMuPDF.

Extracts page text, best-effort tables, and optionally OCRs image-only pages when
rapidocr-onnxruntime and OpenCV are installed. OCR is optional: missing OCR
libraries do not make normal PDF ingestion fail.
"""

from __future__ import annotations

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id

_WATERMARK_MARKERS = (
    "标准资料网",
    "标准分享网",
    "WWW.PV265.COM",
    "www.bzfxw.com",
    "免费下载",
)


class PdfLoader(Loader):
    """PyMuPDF driven PDF loader with optional table extraction and OCR."""

    def supported_mimes(self) -> set[str]:
        return {"application/pdf"}

    def load(
        self,
        source: str,
        tenant_id: str = "default",
        access_groups: list[str] | None = None,
    ) -> Document:
        try:
            import fitz
        except ImportError as e:
            raise ImportError(
                "PdfLoader requires PyMuPDF. Install it with: pip install pymupdf"
            ) from e

        text_parts: list[str] = []
        tables_total = 0
        page_count = 0
        # Collect some "fallback" content as a backup
        fallback_parts: list[str] = []

        with fitz.open(source) as doc:
            page_count = doc.page_count
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                tables_md, tables_n = self._extract_tables(page)
                native_text = text.strip()

                if tables_md or _has_meaningful_native_text(native_text):
                    parts = [f"--- Page {i} ---"]
                    if native_text:
                        parts.append(native_text)
                    if tables_md:
                        parts.append(tables_md)
                    text_parts.append("\n".join(parts))
                else:
                    # Try OCR first
                    ocr_text = self._ocr_page(page)
                    if ocr_text.strip():
                        text_parts.append(f"--- Page {i} (OCR) ---\n{ocr_text.strip()}")
                    elif native_text:
                        # As a fallback, keep the original text even with watermarks
                        # But mark it as fallback
                        fallback_parts.append(f"--- Page {i} (fallback) ---\n{native_text}")

                tables_total += tables_n

        # Use quality content first
        content = "\n\n".join(text_parts).strip()
        # If no quality content but we have fallback, use the fallback
        if not content and fallback_parts:
            content = "\n\n".join(fallback_parts).strip()
        # Only error if we have absolutely no content at all
        if not content:
            raise ValueError(
                "PDF produced no extractable text. If it is a scanned PDF, "
                "install OCR dependencies: pip install rapidocr-onnxruntime opencv-python numpy"
            )

        return Document(
            doc_id=_gen_doc_id(source, content),
            source=source,
            mime="application/pdf",
            content=content,
            meta={
                "ext": "pdf",
                "pages": page_count,
                "extracted_pages": len(text_parts),
                "tables_count": tables_total,
            },
            tenant_id=tenant_id,
            access_groups=list(access_groups or []),
        )

    def _extract_tables(self, page) -> tuple[str, int]:
        """Return extracted tables as markdown plus the number of detected tables."""
        find = getattr(page, "find_tables", None)
        if find is None:
            return "", 0
        try:
            finder = find()
        except Exception:
            return "", 0

        tables = getattr(finder, "tables", None)
        if tables is None:
            tables = finder if isinstance(finder, list) else []
        if not tables:
            return "", 0

        md_parts: list[str] = []
        rendered = 0
        for table in tables:
            try:
                rows = table.extract()
            except Exception:
                continue
            if not rows:
                continue

            header = [str(cell or "") for cell in rows[0]]
            body = rows[1:]
            md_parts.append("| " + " | ".join(header) + " |")
            md_parts.append("| " + " | ".join("---" for _ in header) + " |")
            for row in body:
                cells = [str(cell or "") for cell in row]
                cells = cells + [""] * (len(header) - len(cells))
                md_parts.append("| " + " | ".join(cells[: len(header)]) + " |")
            md_parts.append("")
            rendered += 1

        return "\n".join(md_parts), rendered

    def _ocr_page(self, page) -> str:
        """OCR a single rendered PDF page. Returns an empty string on failure."""
        try:
            pix = page.get_pixmap(dpi=200)
            return self._ocr_page_image(pix.tobytes("png"))
        except Exception:
            return ""

    def _ocr_page_image(self, img_bytes: bytes) -> str:
        """OCR PNG bytes with rapidocr-onnxruntime when optional deps exist."""
        try:
            import numpy as np
        except ImportError:
            return ""

        img = _decode_png(np.frombuffer(img_bytes, dtype=np.uint8))
        if img is None:
            return ""

        try:
            ocr = _get_rapidocr()
            result, _ = ocr(img)
        except Exception:
            return ""

        if not result:
            return ""
        lines = [item[1] for item in result if item and len(item) >= 2 and item[1]]
        return "\n".join(lines)


_RAPID_OCR = None


def _get_rapidocr():
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def _decode_png(arr) -> "object | None":
    try:
        import cv2

        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except ImportError:
        return None


def _has_meaningful_native_text(text: str) -> bool:
    if not text:
        return False
    compact = "".join(ch for ch in text if not ch.isspace())
    cleaned = compact
    for marker in _WATERMARK_MARKERS:
        cleaned = cleaned.replace(marker, "")
    # If there's still content after cleaning, consider it meaningful
    # Keep anything that's not 100% watermark
    if not cleaned:
        return False
    # More relaxed:只要不是全水印就保留，国标PDF前几页文本少
    return True
