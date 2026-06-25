"""Loader 路由：按扩展名/mime 选择 loader。"""

from __future__ import annotations

import os

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import TextLoader
from standard_rag.loaders.code import CodeLoader, detect_language
from standard_rag.loaders.html import HtmlLoader
from standard_rag.loaders.markdown import MarkdownLoader

_EXT_MAP = {
    "md": "markdown", "markdown": "markdown",
    "html": "html", "htm": "html",
    "txt": "text",
    "pdf": "pdf",
    "docx": "word",
    "xlsx": "excel",
    "pptx": "ppt",
}


class LoaderRouter:
    """按 source 扩展名选择 Loader；未知扩展名退化为 TextLoader。"""

    def __init__(self) -> None:
        self._markdown = MarkdownLoader()
        self._html = HtmlLoader()
        self._text = TextLoader()
        self._code = CodeLoader()

    def select(self, source: str) -> Loader:
        ext = os.path.splitext(source)[1].lstrip(".").lower()
        kind = _EXT_MAP.get(ext, "text")
        # 代码文件优先识别
        if detect_language(source):
            return self._code
        if kind == "markdown":
            return self._markdown
        if kind == "html":
            return self._html
        if kind == "pdf":
            from standard_rag.loaders.pdf import PdfLoader
            return PdfLoader()
        if kind == "word":
            from standard_rag.loaders.office import WordLoader
            return WordLoader()
        if kind == "excel":
            from standard_rag.loaders.office import ExcelLoader
            return ExcelLoader()
        if kind == "ppt":
            from standard_rag.loaders.office import PptLoader
            return PptLoader()
        return self._text

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        return self.select(source).load(source, tenant_id=tenant_id, access_groups=access_groups)
