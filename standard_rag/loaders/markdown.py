"""Markdown 加载器：直接读取文本，mime 标记为 text/markdown。"""

from __future__ import annotations

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id


class MarkdownLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return {"text/markdown"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        with open(source, "r", encoding="utf-8") as f:
            content = f.read()
        return Document(
            doc_id=_gen_doc_id(source, content),
            source=source,
            mime="text/markdown",
            content=content,
            meta={"ext": "md"},
            tenant_id=tenant_id,
            access_groups=list(access_groups or []),
        )
