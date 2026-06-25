"""Loader 路由：按扩展名/mime 选择 loader。"""

from __future__ import annotations

import os

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import TextLoader
from standard_rag.loaders.html import HtmlLoader
from standard_rag.loaders.markdown import MarkdownLoader

_EXT_MAP = {
    "md": "markdown", "markdown": "markdown",
    "html": "html", "htm": "html",
    "txt": "text",
}


class LoaderRouter:
    """按 source 扩展名选择 Loader；未知扩展名退化为 TextLoader。"""

    def __init__(self) -> None:
        self._markdown = MarkdownLoader()
        self._html = HtmlLoader()
        self._text = TextLoader()

    def select(self, source: str) -> Loader:
        ext = os.path.splitext(source)[1].lstrip(".").lower()
        kind = _EXT_MAP.get(ext, "text")
        if kind == "markdown":
            return self._markdown
        if kind == "html":
            return self._html
        return self._text

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        return self.select(source).load(source, tenant_id=tenant_id, access_groups=access_groups)
