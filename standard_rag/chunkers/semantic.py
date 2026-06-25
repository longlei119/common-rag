"""语义滑窗切分器（semantic chunking）。

设计文档 §4 第 86 行 + §7.2 兜底：递归 + 语义滑窗二段。
策略：先按句子切分，计算相邻句子的 embedding 相似度；
相似度低于阈值处断开成新块，单块不超过 max_chunk_size。
"""

from __future__ import annotations

import re

from standard_rag.chunkers.recursive import _estimate_tokens
from standard_rag.core.interfaces import Chunker, Embedder
from standard_rag.core.types import Chunk, Document

_SENT_SPLIT = re.compile(r"(?<=[。！？!?.?\n])")


class SemanticChunker(Chunker):
    """基于 embedding 相似度的语义滑窗切分。"""

    def __init__(
        self,
        embedder: Embedder,
        max_chunk_size: int = 512,
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 32,
    ):
        assert max_chunk_size > 0
        self.embedder = embedder
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size

    def name(self) -> str:
        return "semantic"

    def chunk(self, doc: Document) -> list[Chunk]:
        text = (doc.content or "").strip()
        if not text:
            return []
        sentences = [s for s in _SENT_SPLIT.split(text) if s.strip()]
        if not sentences:
            return []
        # 单句超长时硬切（保证不超过上限是硬约束）
        sentences = self._split_long(sentences)
        if len(sentences) == 1:
            return self._to_chunks(doc, sentences)

        # 计算相邻句子相似度
        vecs = self.embedder.embed(sentences)
        sims = [_cosine(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]

        # 按相似度断点 + 大小上限切分
        blocks: list[str] = []
        buf = sentences[0]
        for i in range(1, len(sentences)):
            should_break = (
                sims[i - 1] < self.similarity_threshold
                or len(buf) + len(sentences[i]) > self.max_chunk_size
            )
            if should_break:
                if len(buf) >= self.min_chunk_size or not blocks:
                    blocks.append(buf)
                    buf = sentences[i]
                else:
                    if blocks:
                        blocks[-1] = blocks[-1] + buf
                        buf = sentences[i]
                    else:
                        buf = buf + sentences[i]
            else:
                buf = buf + sentences[i]
        if buf:
            blocks.append(buf)
        return self._to_chunks(doc, blocks)

    def _split_long(self, sentences: list[str]) -> list[str]:
        out: list[str] = []
        for s in sentences:
            if len(s) <= self.max_chunk_size:
                out.append(s)
            else:
                for i in range(0, len(s), self.max_chunk_size):
                    out.append(s[i : i + self.max_chunk_size])
        return out

    def _to_chunks(self, doc: Document, blocks: list[str]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for idx, content in enumerate(blocks, start=1):
            content = content.strip()
            if not content:
                continue
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#S{idx:04d}",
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


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
