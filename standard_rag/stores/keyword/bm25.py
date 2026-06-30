"""内存 BM25 关键词检索（rank-bm25 算法实现，零依赖）。"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from standard_rag.core.interfaces import KeywordStore
from standard_rag.core.types import Chunk
from standard_rag.retrieval.text import chunk_search_text
from standard_rag.stores.vector.inmemory import _match_filters

_TOKEN = re.compile(r"[a-zA-Z0-9_]+|[一-鿿]")


def _tokenize(text: str) -> list[str]:
    """中英文混合切词：英文按词，中文按单字（适合短文本 BM25）。"""
    tokens = []
    for t in _TOKEN.findall(text.lower()):
        if t:
            # 英文词直接添加，中文单字逐字添加
            if re.match(r"[a-zA-Z0-9_]+", t):
                tokens.append(t)
            else:
                # 中文按单字切分
                for char in t:
                    tokens.append(char)
    return tokens


class InMemoryBM25Store(KeywordStore):
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, Chunk] = {}
        self._tokens: dict[str, list[str]] = {}
        self._df: dict[str, int] = defaultdict(int)
        self._avg_len: float = 0.0

    def upsert(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            # 先删后插（覆盖）
            if c.chunk_id in self._chunks:
                self._remove_from_index(c.chunk_id)
            self._chunks[c.chunk_id] = c
            toks = _tokenize(chunk_search_text(c))
            self._tokens[c.chunk_id] = toks
            for term in set(toks):
                self._df[term] += 1
        self._recompute_avg_len()

    def search(self, query: str, top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        q_terms = _tokenize(query)
        if not q_terms:
            return []
        n = len(self._chunks)
        scored: list[tuple[Chunk, float]] = []
        for cid, chunk in self._chunks.items():
            if not _match_filters(chunk, filters):
                continue
            toks = self._tokens[cid]
            score = self._bm25_score(q_terms, toks, n)
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def delete_by_doc(self, doc_id: str) -> int:
        to_del = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        for cid in to_del:
            self._remove_from_index(cid)
        self._recompute_avg_len()
        return len(to_del)

    def _bm25_score(self, q_terms: list[str], doc_tokens: list[str], n: int) -> float:
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            f = tf[term]
            denom = f + self.k1 * (1 - self.b + self.b * (dl / max(self._avg_len, 1)))
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def _remove_from_index(self, cid: str) -> None:
        chunk = self._chunks.pop(cid, None)
        toks = self._tokens.pop(cid, [])
        if chunk is None:
            return
        for term in set(toks):
            self._df[term] -= 1
            if self._df[term] <= 0:
                self._df.pop(term, None)

    def _recompute_avg_len(self) -> None:
        if not self._tokens:
            self._avg_len = 0.0
            return
        self._avg_len = sum(len(t) for t in self._tokens.values()) / len(self._tokens)
