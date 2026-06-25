"""切分器路由：按文档 mime/扩展名自动选择。"""

from __future__ import annotations

from standard_rag.chunkers.recursive import RecursiveChunker
from standard_rag.chunkers.structural import StructuralChunker
from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Document


class ChunkerRouter:
    """根据 Document.mime 与 source 扩展名选择 Chunker。"""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self._recursive = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
        self._structural = StructuralChunker(chunk_size=chunk_size, overlap=overlap)
        self._default = self._recursive

    def select(self, doc: Document) -> Chunker:
        mime = (doc.mime or "").lower()
        ext = doc.source.rsplit(".", 1)[-1].lower() if "." in doc.source else ""
        if mime == "text/markdown" or ext in {"md", "markdown"}:
            return self._structural
        if mime in {"text/html", "application/xhtml+xml"} or ext in {"html", "htm"}:
            return self._structural
        return self._default

    def chunk(self, doc: Document):
        return self.select(doc).chunk(doc)
