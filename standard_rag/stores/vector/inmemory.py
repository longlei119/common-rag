"""内存向量库（用于测试与小规模场景）。

用余弦相似度，支持 tenant_id / doc_id 过滤。
"""

from __future__ import annotations

import math
from typing import Any

from standard_rag.core.interfaces import VectorStore
from standard_rag.core.types import Chunk


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}        # chunk_id -> Chunk
        self._vectors: dict[str, list[float]] = {}

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        assert len(chunks) == len(vectors)
        for c, v in zip(chunks, vectors):
            self._chunks[c.chunk_id] = c
            self._vectors[c.chunk_id] = v

    def search(self, query_vec: list[float], top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        scored: list[tuple[Chunk, float]] = []
        for cid, chunk in self._chunks.items():
            if not _match_filters(chunk, filters):
                continue
            score = _cosine(query_vec, self._vectors[cid])
            scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def delete_by_doc(self, doc_id: str) -> int:
        to_del = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        for cid in to_del:
            del self._chunks[cid]
            self._vectors.pop(cid, None)
        return len(to_del)

    def get_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]


def _match_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for k, v in filters.items():
        if k == "tenant_id":
            if chunk.tenant_id != v:
                return False
        elif k == "doc_id":
            if chunk.doc_id != v:
                return False
        elif k == "kb_id":
            if chunk.meta.get("kb_id") != v:
                return False
        elif k == "access_groups":
            user_groups = set(v or [])
            chunk_groups = set(chunk.access_groups or [])
            if not (user_groups & chunk_groups):
                return False
    return True
