"""结构感知切分器（Markdown / HTML）。

按标题层级切分，section 字段记录标题路径，如 "第一章 / 1.1 概述"。
"""

from __future__ import annotations

import re

from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Chunk, Document
from standard_rag.chunkers.recursive import RecursiveChunker, _estimate_tokens

_MD_HEADER = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_NUMBERED_HEADER = re.compile(
    r"^[ \t]*(\d+(?:\.\d+){0,5})[\.、]?[ \t\n]+([^\n|]{1,80})[ \t]*$",
    re.MULTILINE,
)

# 用于清理标题中的装饰性字符（目录中的点号、页码等）
_TITLE_CLEANUP = re.compile(r'[．.。…]{2,}.*$')  # 匹配连续的点号及其后的内容（页码）


def _looks_like_numbered_header(title: str) -> bool:
    stripped = title.strip()
    if not stripped:
        return False
    if re.search(r"[。；;:：,，]$", stripped):
        return False
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", stripped))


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
            # 跳过空内容的 section（一级标题占位）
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
        matches = self._find_headers(text)
        if not matches:
            return [("", text)]
        sections: list[tuple[str, str]] = []
        # 头部（首个标题前的内容）
        if matches[0][0] > 0:
            head = text[:matches[0][0]].strip()
            if head:
                sections.append(("", head))
        stack: list[tuple[int, str]] = []   # [(level, title)]
        for i, (_match_start, match_end, level, title) in enumerate(matches):
            # 维护层级栈
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = " / ".join(t for _, t in stack)
            start = match_end
            end = matches[i + 1][0] if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()

            # 即使 body 为空，也要记录标题（用于层级维护）
            # 但只有非空 body 才作为实际分块
            if body:
                sections.append((path, body))
            elif level == 1:  # 一级标题即使空内容也保留，用于层级占位
                sections.append((path, ""))
        return sections

    def _find_headers(self, text: str) -> list[tuple[int, int, int, str]]:
        headers: list[tuple[int, int, int, str]] = []
        md_spans: list[tuple[int, int]] = []
        for m in _MD_HEADER.finditer(text):
            md_spans.append((m.start(), m.end()))
            headers.append((m.start(), m.end(), len(m.group(1)), m.group(2).strip()))

        for m in _NUMBERED_HEADER.finditer(text):
            if any(start <= m.start() < end for start, end in md_spans):
                continue
            title_tail = m.group(2).strip()
            if not _looks_like_numbered_header(title_tail):
                continue
            number = m.group(1).rstrip(".")
            level = min(number.count(".") + 1, 6)

            # 清理标题：去掉目录中的点号和页码
            cleaned_title = _TITLE_CLEANUP.sub('', title_tail).strip()

            headers.append((m.start(), m.end(), level, f"{number} {cleaned_title}"))

        headers.sort(key=lambda item: item[0])
        return headers
