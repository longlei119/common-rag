"""PDF loader：基于 PyMuPDF（fitz），可选依赖。

支持：
- 文本提取（page.get_text）
- 表格抽取（page.find_tables，PyMuPDF >= 1.23）→ markdown 行写入 content + meta.tables
- 扫描件 OCR（rapidocr-onnxruntime，懒加载；未安装抛带安装提示的 ImportError）

设计文档 §2.1 第 23 行：PDF 含扫描件、表格、图表。
"""

from __future__ import annotations

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id


class PdfLoader(Loader):
    """PyMuPDF 驱动的 PDF loader，支持表格 + 扫描件 OCR。"""

    def supported_mimes(self) -> set[str]:
        return {"application/pdf"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        try:
            import fitz  # PyMuPDF
        except ImportError as e:
            raise ImportError("PdfLoader 需要 PyMuPDF：pip install pymupdf") from e

        text_parts: list[str] = []
        tables_total = 0
        with fitz.open(source) as doc:
            for i, page in enumerate(doc, start=1):
                # 1) 文本
                t = page.get_text("text") or ""
                # 2) 表格
                tables_md, tables_n = self._extract_tables(page)
                if t.strip() or tables_md:
                    parts = [f"--- Page {i} ---"]
                    if t.strip():
                        parts.append(t.strip())
                    if tables_md:
                        parts.append(tables_md)
                    text_parts.append("\n".join(parts))
                else:
                    # 3) 扫描件 OCR（页面无文本时尝试）
                    ocr_text = self._ocr_page(page)
                    if ocr_text:
                        text_parts.append(f"--- Page {i} (OCR) ---\n{ocr_text}")
                tables_total += tables_n

        content = "\n\n".join(text_parts)
        return Document(
            doc_id=_gen_doc_id(source, content),
            source=source, mime="application/pdf",
            content=content,
            meta={
                "ext": "pdf",
                "pages": len(text_parts),
                "tables_count": tables_total,
            },
            tenant_id=tenant_id, access_groups=list(access_groups or []),
        )

    def _extract_tables(self, page) -> tuple[str, int]:
        """抽取页面表格，返回 (markdown 文本, 表格数)。无表格返回 ('', 0)。"""
        find = getattr(page, "find_tables", None)
        if find is None:
            return "", 0
        try:
            finder = find()
        except Exception:
            return "", 0
        # PyMuPDF 不同版本：TableFinder 对象有 .tables 属性，或直接返回 list
        tabs = getattr(finder, "tables", None)
        if tabs is None:
            tabs = finder if isinstance(finder, list) else []
        if not tabs:
            return "", 0
        md_parts: list[str] = []
        for tab in tabs:
            rows = tab.extract()
            if not rows:
                continue
            # 转 markdown 表格
            header = rows[0]
            body = rows[1:]
            md_parts.append("| " + " | ".join(str(c or "") for c in header) + " |")
            md_parts.append("| " + " | ".join("---" for _ in header) + " |")
            for row in body:
                # 补齐列数
                cells = list(row) + [""] * (len(header) - len(row))
                md_parts.append("| " + " | ".join(str(c or "") for c in cells[:len(header)]) + " |")
            md_parts.append("")
        return "\n".join(md_parts), len(tabs)

    def _ocr_page(self, page) -> str:
        """对单页做 OCR，返回文本。需页面渲染为图片后送 rapidocr。"""
        try:
            pix = page.get_pixmap(dpi=200)
        except Exception:
            return ""
        img_bytes = pix.tobytes("png")
        return self._ocr_page_image(img_bytes)

    def _ocr_page_image(self, img_bytes: bytes) -> str:
        """对 PNG 字节做 OCR。rapidocr-onnxruntime 懒加载。"""
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as e:
            raise ImportError(
                "PdfLoader 的扫描件 OCR 需要 rapidocr-onnxruntime："
                "pip install rapidocr-onnxruntime"
            ) from e
        import numpy as np
        # PNG bytes → ndarray
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = _decode_png(arr)
        if img is None:
            return ""
        ocr = _get_rapidocr()
        result, _ = ocr(img)
        if not result:
            return ""
        # result: list of [box, text, score]
        lines = [item[1] for item in result if item and len(item) >= 2]
        return "\n".join(lines)


# ---- 模块级单例缓存（避免重复加载 OCR 模型）----
_RAPID_OCR = None


def _get_rapidocr():
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def _decode_png(arr) -> "object | None":
    """用 opencv 解码 PNG bytes 为 ndarray；opencv 不可用时返回 None。"""
    try:
        import cv2
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except ImportError:
        return None
