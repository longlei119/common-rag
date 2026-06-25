"""切分器路由：按文档 mime/扩展名自动选择。"""

from __future__ import annotations

from standard_rag.chunkers.code import CodeChunker
from standard_rag.chunkers.hierarchical import HierarchicalChunker
from standard_rag.chunkers.recursive import RecursiveChunker
from standard_rag.chunkers.structural import StructuralChunker
from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Document

# 长文档阈值（字符数），超过则走父子分块（设计文档 §7.2）
_LONG_DOC_THRESHOLD = 100_000


class ChunkerRouter:
    """根据 Document.mime 与 source 扩展名选择 Chunker。"""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self._recursive = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
        self._structural = StructuralChunker(chunk_size=chunk_size, overlap=overlap)
        self._code = CodeChunker()
        self._hierarchical = HierarchicalChunker(
            parent_size=chunk_size * 2, child_size=chunk_size,
        )
        self._default = self._recursive

    def select(self, doc: Document) -> Chunker:
        mime = (doc.mime or "").lower()
        ext = doc.source.rsplit(".", 1)[-1].lower() if "." in doc.source else ""
        # 长文档优先走父子分块
        if len(doc.content or "") > _LONG_DOC_THRESHOLD:
            return self._hierarchical
        if mime == "text/markdown" or ext in {"md", "markdown"}:
            return self._structural
        if mime in {"text/html", "application/xhtml+xml"} or ext in {"html", "htm"}:
            return self._structural
        if mime.startswith("text/x-") or mime in {"text/javascript", "text/typescript", "application/sql"}:
            return self._code
        if doc.meta.get("language"):
            return self._code
        return self._default

    def chunk(self, doc: Document):
        return self.select(doc).chunk(doc)
