"""代码 AST 切分器（v0.1 正则简化版，按函数/类粒度）。

按缩进块识别函数与类，保留 imports。section 字段记录符号路径。
生产建议替换为 tree-sitter 实现。
"""

from __future__ import annotations

import re

from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Chunk, Document
from standard_rag.chunkers.recursive import _estimate_tokens

# 顶层 def/class（Python 风格，多数语言类似）
_TOP_DEF = re.compile(r"^(class|def|function|func|fn|public|private|static)?\s*"
                      r"((?:class|def|function|func|fn)\s+\w+)", re.MULTILINE)


class CodeChunker(Chunker):
    def __init__(self, chunk_size: int = 800, overlap: int = 0) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def name(self) -> str:
        return "code"

    def chunk(self, doc: Document) -> list[Chunk]:
        text = doc.content or ""
        if not text.strip():
            return []
        lines = text.splitlines(keepends=True)
        # 识别 imports 段（顶部连续的 import/from/import 语句）
        import_end = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(("import ", "from ", "using ", "require(", "#include")):
                import_end = i + 1
            elif stripped == "" and import_end == i:
                continue
            elif import_end > 0:
                break
        chunks: list[Chunk] = []
        idx = 0

        # imports 块
        if import_end > 0:
            import_text = "".join(lines[:import_end])
            if import_text.strip():
                idx += 1
                chunks.append(self._make_chunk(doc, idx, "imports", import_text))

        # 识别顶层定义块
        body = lines[import_end:]
        i = 0
        current_symbol: str | None = None
        current_lines: list[str] = []
        while i < len(body):
            line = body[i]
            m = _match_def(line)
            if m:
                # flush 上一段
                if current_lines:
                    idx += 1
                    chunks.append(self._make_chunk(doc, idx, current_symbol or "block",
                                                   "".join(current_lines)))
                current_symbol = m
                current_lines = [line]
            else:
                current_lines.append(line)
            i += 1
        if current_lines:
            idx += 1
            chunks.append(self._make_chunk(doc, idx, current_symbol or "block",
                                           "".join(current_lines)))

        # 过长块再硬切
        return self._split_long(chunks, doc)

    def _make_chunk(self, doc: Document, idx: int, section: str, content: str) -> Chunk:
        content = content.rstrip()
        return Chunk(
            chunk_id=f"{doc.doc_id}#{idx:04d}",
            doc_id=doc.doc_id, tenant_id=doc.tenant_id,
            content=content, tokens=_estimate_tokens(content),
            section=section, meta=dict(doc.meta),
            access_groups=list(doc.access_groups),
        )

    def _split_long(self, chunks: list[Chunk], doc: Document) -> list[Chunk]:
        out: list[Chunk] = []
        next_idx = len(chunks) + 1
        for c in chunks:
            if len(c.content) <= self.chunk_size * 2:
                out.append(c)
                continue
            # 硬切
            text = c.content
            for j in range(0, len(text), self.chunk_size):
                piece = text[j:j + self.chunk_size]
                if not piece.strip():
                    continue
                out.append(Chunk(
                    chunk_id=f"{doc.doc_id}#{next_idx:04d}",
                    doc_id=doc.doc_id, tenant_id=doc.tenant_id,
                    content=piece, tokens=_estimate_tokens(piece),
                    section=f"{c.section} (part)", meta=dict(doc.meta),
                    access_groups=list(doc.access_groups),
                ))
                next_idx += 1
        return out


_DEF_RE = re.compile(r"^\s*(class|def|function|func|fn)\s+(\w+)")


def _match_def(line: str) -> str | None:
    m = _DEF_RE.match(line)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return None
