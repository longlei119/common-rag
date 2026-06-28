"""递归文本切分器。

按分隔符层级递归切分：段落 → 句子 → 字符，直到每块不超过 chunk_size（按字符数估算）。
overlap 在句子层级以尾部回填方式实现，保证相邻 chunk 共享部分内容。
"""

from __future__ import annotations

import re

from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Chunk, Document

# 分隔符层级（由粗到细）。每层是"分隔符正则 + 是否保留分隔符"
_SEP_LAYERS: list[tuple[str, bool]] = [
    (r"\n\s*\n", True),   # 空行（段落）
    (r"\n", True),        # 单换行
    (r"[。！？!?.?]", True),  # 句子结束
    (r"[，,；;]", True),  # 子句
    (r"\s+", False),      # 空白
    (r"", False),         # 字符兜底
]


def _split_layer(text: str, pattern: str, keep: bool) -> list[str]:
    """按 pattern 切分。keep=True 时把分隔符附在前一段尾部。"""
    if not pattern:
        return list(text)
    if not keep:
        return [p for p in re.split(pattern, text) if p]
    # 用捕获组保留分隔符，re.split 会把分隔符作为独立元素返回
    raw = re.split(rf"({pattern})", text)
    parts: list[str] = []
    i = 0
    while i < len(raw):
        seg = raw[i]
        if i + 1 < len(raw) and raw[i + 1]:
            seg = seg + raw[i + 1]   # 分隔符附在当前段尾部
        if seg:
            parts.append(seg)
        i += 2
    return parts


def _estimate_tokens(text: str) -> int:
    """粗略 token 估算：中文 1 字 ≈ 1 token，英文 ≈ 0.25 token/字符。"""
    zh = sum(1 for c in text if "一" <= c <= "鿿")
    other = len(text) - zh
    return zh + max(0, other) // 4


class RecursiveChunker(Chunker):
    """递归字符切分器（类 LangChain RecursiveCharacterTextSplitter）。"""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        assert chunk_size > 0 and overlap >= 0 and overlap < chunk_size
        self.chunk_size = chunk_size
        self.overlap = overlap

    def name(self) -> str:
        return "recursive"

    def chunk(self, doc: Document) -> list[Chunk]:
        text = doc.content or ""
        if not text.strip():
            return []
        # 先按字符数粗切（保证不超过上限），用递归分隔符尽量在自然边界切
        blocks = self._recursive_split(text, self.chunk_size)
        # 合并过短块
        merged = self._merge(blocks, self.chunk_size)
        # 应用 overlap（在合并后的块上做尾部回填）
        final = self._apply_overlap(merged, self.overlap) if self.overlap > 0 else merged
        return self._to_chunks(doc, final)

    def _recursive_split(self, text: str, limit: int) -> list[str]:
        if len(text) <= limit:
            return [text]
        for pattern, keep in _SEP_LAYERS:
            parts = _split_layer(text, pattern, keep)
            if len(parts) < 2:
                continue
            result: list[str] = []
            buf = ""
            for p in parts:
                if len(p) > limit:
                    if buf:
                        result.append(buf)
                        buf = ""
                    result.extend(self._recursive_split(p, limit))
                    continue
                if len(buf) + len(p) <= limit:
                    buf += p
                else:
                    if buf:
                        result.append(buf)
                    buf = p
            if buf:
                result.append(buf)
            return result
        # 兜底：硬切
        return [text[i:i + limit] for i in range(0, len(text), limit)]

    def _merge(self, blocks: list[str], limit: int) -> list[str]:
        merged: list[str] = []
        for b in blocks:
            if not b:
                continue
            if merged and len(merged[-1]) + len(b) <= limit:
                merged[-1] += b
            else:
                merged.append(b)
        return merged

    def _apply_overlap(self, blocks: list[str], overlap: int) -> list[str]:
        if len(blocks) < 2 or overlap <= 0:
            return blocks
        out = [blocks[0]]
        for i in range(1, len(blocks)):
            prev_tail = blocks[i - 1][-overlap:]
            out.append(prev_tail + blocks[i])
        return out

    def _to_chunks(self, doc: Document, blocks: list[str]) -> list[Chunk]:
        chunks: list[Chunk] = []
        # 从 source 提取文件名
        import os
        filename = os.path.basename(doc.source) if doc.source else ""
        for idx, content in enumerate(blocks, start=1):
            content = content.strip()
            if not content:
                continue
            # 第一个 chunk 前面加上文件名，提高检索命中率
            if idx == 1 and filename:
                content = f"【文件名】{filename}\n{content}"
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{idx:04d}",
                doc_id=doc.doc_id,
                tenant_id=doc.tenant_id,
                content=content,
                tokens=_estimate_tokens(content),
                parent_chunk_id=None,
                section=None,
                meta=dict(doc.meta),
                access_groups=list(doc.access_groups),
                is_table=False,
            ))
        return chunks
