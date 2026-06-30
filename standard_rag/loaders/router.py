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
    "doc": "word_legacy",  # 旧版 Word 格式，暂不支持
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
        # 过滤 macOS 元数据文件（._ 开头的文件）
        filename = os.path.basename(source)
        if filename.startswith("._"):
            # 返回一个会抛出错误的 loader，或返回空文档的 loader
            # 这里我们返回 TextLoader，它会在加载时失败
            raise ValueError(f"跳过 macOS 元数据文件: {filename}")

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
        if kind == "word_legacy":
            raise ValueError(
                f"暂不支持旧版 Word 格式 (.doc)，请将文件转换为 .docx 格式: {os.path.basename(source)}"
            )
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
