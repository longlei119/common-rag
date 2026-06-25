"""语义滑窗切分器测试。"""

from __future__ import annotations

from standard_rag.chunkers.semantic import SemanticChunker
from standard_rag.core.types import Document


class _FakeEmbedder:
    """确定性假 embedder：把每个字符的 ord 归一化到 [0,1]，
    相同字符的向量相同，不同字符向量不同。"""

    def __init__(self, dim: int = 8):
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self._dim
            if t:
                for i, c in enumerate(t[: self._dim]):
                    v[i] = (ord(c) % 128) / 128.0
            out.append(v)
        return out

    def dim(self) -> int:
        return self._dim


def _doc(content: str) -> Document:
    return Document(
        doc_id="d1", source="t.txt", mime="text/plain",
        content=content, tenant_id="t1",
    )


def test_basic_chunking():
    """能产出非空 chunk。"""
    emb = _FakeEmbedder()
    chunker = SemanticChunker(embedder=emb, max_chunk_size=200, similarity_threshold=0.5)
    chunks = chunker.chunk(_doc("第一段内容。第二段内容。第三段内容。"))
    assert len(chunks) >= 1
    assert all(c.content.strip() for c in chunks)


def test_respects_max_size():
    """单块不超过 max_chunk_size（按字符数）。"""
    text = "A" * 500 + " B" * 500
    emb = _FakeEmbedder()
    chunker = SemanticChunker(embedder=emb, max_chunk_size=100, similarity_threshold=0.0)
    chunks = chunker.chunk(_doc(text))
    assert all(len(c.content) <= 100 for c in chunks)


def test_empty_doc():
    emb = _FakeEmbedder()
    chunker = SemanticChunker(embedder=emb)
    assert chunker.chunk(_doc("")) == []
