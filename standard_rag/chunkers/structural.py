"""结构感知切分器（Markdown / HTML）。

按标题层级切分，section 字段记录标题路径，如 "第一章 / 1.1 概述"。
"""

from __future__ import annotations

import re

from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Chunk, Document
from standard_rag.chunkers.recursive import RecursiveChunker, _estimate_tokens

_MD_HEADER = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


class StructuralChunker(Chunker):
    """按 Markdown 标题树切分。"""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._fallback = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)

    def name(self) -> str:
        return "structural"

    def chunk(self, doc: Document) -> list[Chunk]:
        text = doc.content or ""
        if not text.strip():
            return []
        sections = self._split_by_headers(text)
        chunks: list[Chunk] = []
        idx = 0
        for section_path, body in sections:
            if not body.strip():
                continue
            sub_chunks = self._fallback.chunk(Document(
                doc_id=doc.doc_id, source=doc.source, mime=doc.mime,
                content=body, meta=dict(doc.meta),
                tenant_id=doc.tenant_id, access_groups=list(doc.access_groups),
            ))
            for sc in sub_chunks:
                idx += 1
                sc.chunk_id = f"{doc.doc_id}#{idx:04d}"
                sc.section = section_path
                chunks.append(sc)
        # 无标题时退化为递归切分
        if not chunks:
            chunks = self._fallback.chunk(doc)
        return chunks

    def _split_by_headers(self, text: str) -> list[tuple[str, str]]:
        """返回 [(section_path, body), ...]。"""
        matches = list(_MD_HEADER.finditer(text))
        if not matches:
            return [("", text)]
        sections: list[tuple[str, str]] = []
        # 头部（首个标题前的内容）
        if matches[0].start() > 0:
            head = text[:matches[0].start()].strip()
            if head:
                sections.append(("", head))
        stack: list[tuple[int, str]] = []   # [(level, title)]
        for i, m in enumerate(matches):
            level = len(m.group(1))
            title = m.group(2).strip()
            # 维护层级栈
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = " / ".join(t for _, t in stack)
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            sections.append((path, body))
        return sections
