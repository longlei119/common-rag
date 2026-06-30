"""Chunker router: choose a chunker by document MIME type or extension."""

from __future__ import annotations

from standard_rag.chunkers.code import CodeChunker
from standard_rag.chunkers.hierarchical import HierarchicalChunker
from standard_rag.chunkers.recursive import RecursiveChunker
from standard_rag.chunkers.structural import StructuralChunker
from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Document

_LONG_DOC_THRESHOLD = 100_000
_WORD_MIMES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
_PDF_MIME = "application/pdf"


class ChunkerRouter:
    """Select a chunker for a document."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._recursive = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
        self._structural = StructuralChunker(chunk_size=chunk_size, overlap=overlap)
        self._code = CodeChunker(chunk_size=chunk_size, overlap=0)
        self._hierarchical = HierarchicalChunker(
            parent_size=chunk_size * 2,
            child_size=chunk_size,
        )
        self._default = self._recursive

    def select(self, doc: Document) -> Chunker:
        mime = (doc.mime or "").lower()
        ext = doc.source.rsplit(".", 1)[-1].lower() if "." in doc.source else ""
        if mime in _WORD_MIMES or ext == "docx":
            return self._structural
        if mime == _PDF_MIME or ext == "pdf":
            return self._structural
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

    def describe(self, doc: Document) -> str:
        """Return a human-readable description matching select()."""
        mime = (doc.mime or "").lower()
        ext = doc.source.rsplit(".", 1)[-1].lower() if "." in doc.source else ""

        if mime in _WORD_MIMES or ext == "docx":
            return (
                "结构感知（Word标题树）"
                f",chunk_size={self.chunk_size}"
                f",overlap={self.overlap}"
                ",fallback=递归分块"
            )
        if mime == _PDF_MIME or ext == "pdf":
            return (
                "结构感知（标题树）"
                f",chunk_size={self.chunk_size}"
                f",overlap={self.overlap}"
                ",fallback=递归分块"
            )
        if len(doc.content or "") > _LONG_DOC_THRESHOLD:
            return (
                "父子层级分块"
                f",parent_size={self._hierarchical.parent_size}"
                f",child_size={self._hierarchical.child_size}"
                f",child_overlap={self._hierarchical.child_overlap}"
            )
        if mime == "text/markdown" or ext in {"md", "markdown"}:
            return (
                "结构感知（标题树）"
                f",chunk_size={self.chunk_size}"
                f",overlap={self.overlap}"
                ",fallback=递归分块"
            )
        if mime in {"text/html", "application/xhtml+xml"} or ext in {"html", "htm"}:
            return (
                "结构感知（HTML块级结构）"
                f",chunk_size={self.chunk_size}"
                f",overlap={self.overlap}"
                ",fallback=递归分块"
            )
        if mime.startswith("text/x-") or mime in {"text/javascript", "text/typescript", "application/sql"}:
            return f"代码 AST 分块,chunk_size={self._code.chunk_size},overlap={self._code.overlap}"
        if doc.meta.get("language"):
            return f"代码 AST 分块,chunk_size={self._code.chunk_size},overlap={self._code.overlap}"
        return f"递归分块,chunk_size={self.chunk_size},overlap={self.overlap}"

    def chunk(self, doc: Document):
        return self.select(doc).chunk(doc)
