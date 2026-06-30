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
            toc_pages = []  # 记录目录页

            for i, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                tables_md, tables_n = self._extract_tables(page)
                native_text = text.strip()

                # 检测是否是目录页
                is_toc = _is_table_of_contents(native_text)
                if is_toc:
                    toc_pages.append(i)
                    # 目录页不作为正文内容，只保留基本信息
                    # 如果有表格，保留表格内容
                    if tables_md:
                        text_parts.append(f"--- Page {i} (目录，仅表格) ---\n{tables_md}")
                    continue  # 跳过目录页的正文内容

                # Check if native text has encoding issues (garbled characters)
                has_garbled = _has_garbled_text(native_text)

                if has_garbled:
                    # Text is garbled, try OCR first
                    ocr_text = self._ocr_page(page)
                    if ocr_text.strip():
                        # OCR succeeded, use OCR result
                        parts = [f"--- Page {i} (OCR) ---"]
                        parts.append(ocr_text.strip())
                        if tables_md:
                            parts.append(tables_md)
                        text_parts.append("\n".join(parts))
                    elif tables_md:
                        # No OCR but has tables
                        text_parts.append(f"--- Page {i} ---\n{tables_md}")
                    else:
                        # Both OCR and tables failed, fallback to native text
                        fallback_parts.append(f"--- Page {i} (fallback, garbled) ---\n{native_text}")
                elif tables_md or native_text:
                    # Text is good, use native text
                    parts = [f"--- Page {i} ---"]
                    if native_text:
                        parts.append(native_text)
                    if tables_md:
                        parts.append(tables_md)
                    text_parts.append("\n".join(parts))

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


def _has_garbled_text(text: str) -> bool:
    """检测文本是否包含大量乱码字符。

    乱码特征：
    - 私有区域字符
    - 替代字符（）
    - Unicode 补充区域的异常字符
    """
    if not text:
        return False

    # 统计乱码字符
    garbled_count = 0
    total_count = 0

    for ch in text:
        if ch.isspace():
            continue

        total_count += 1

        # 检测乱码特征
        codepoint = ord(ch)

        # 1. 替代字符
        if ch == '':
            garbled_count += 1
            continue

        # 2. 私有使用区域 (PUA): E000-F8FF, F0000-FFFFD, 100000-10FFFD
        if (0xE000 <= codepoint <= 0xF8FF) or \
           (0xF0000 <= codepoint <= 0xFFFFD) or \
           (0x100000 <= codepoint <= 0x10FFFD):
            garbled_count += 1
            continue

        # 3. BMP之外的字符，但不是正常的中日韩字符
        # 正常的CJK字符范围：4E00-9FFF (CJK统一), 3400-4DBF (扩展A), etc.
        if codepoint > 0xFFFF:
            # 如果不是已知的中日韩字符范围，可能是乱码
            if not (0x20000 <= codepoint <= 0x2A6DF or  # CJK扩展B
                    0x2A700 <= codepoint <= 0x2B73F or  # CJK扩展C
                    0x2B740 <= codepoint <= 0x2B81F or  # CJK扩展D
                    0x2B820 <= codepoint <= 0x2CEAF):   # CJK扩展E-F
                garbled_count += 1
                continue

    # 如果超过20%的字符是乱码，判定为乱码文本
    if total_count > 0 and garbled_count / total_count > 0.2:
        return True

    return False


def _is_table_of_contents(text: str) -> bool:
    """检测页面是否是目录页。

    目录页特征：
    - 包含多个章节标题（数字编号）
    - 标题后有大量点号（．．．）和页码
    - 点号占比很高（超过30%）
    """
    if not text:
        return False

    # 统计点号数量
    dot_chars = sum(1 for ch in text if ch in '．.。…')
    total_chars = sum(1 for ch in text if not ch.isspace())

    if total_chars == 0:
        return False

    # 点号占比超过30%，判定为目录页
    if dot_chars / total_chars > 0.3:
        return True

    # 检测是否有连续点号（目录特征）
    import re
    dots_pattern = re.compile(r'[．.]{5,}')
    matches = dots_pattern.findall(text)

    # 超过3处连续点号，判定为目录页
    if len(matches) > 3:
        return True

    return False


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
    return True
