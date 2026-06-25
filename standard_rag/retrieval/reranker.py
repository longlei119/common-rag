"""Cross-Encoder 重排器。

设计文档 §4 第 111 行 + §8 第 4 步 + §3 Reranker 决策：
默认本地 bge-reranker-v2-m3（性价比最高），可切 cohere。
提供 TokenOverlapReranker 作为零依赖兜底（测试/无模型场景）。
"""

from __future__ import annotations

import re
from typing import Protocol

from standard_rag.core.interfaces import Reranker
from standard_rag.core.types import Chunk


def _tokenize(text: str) -> set[str]:
    """简易分词：中英混合，英文按非字母数字切，中文按字。"""
    text = text.lower()
    out: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", text):
        if len(tok) >= 2:
            out.add(tok)
    for ch in text:
        if "一" <= ch <= "鿿":
            out.add(ch)
    return out


class TokenOverlapReranker(Reranker):
    """零依赖兜底重排：基于 query 与 chunk 的 token overlap。"""

    def __init__(self, top_k: int = 20) -> None:
        self.top_k = top_k

    def rerank(self, query: str, chunks: list[Chunk],
               top_k: int) -> list[tuple[Chunk, float]]:
        q_tokens = _tokenize(query)
        scored: list[tuple[Chunk, float]] = []
        for c in chunks:
            c_tokens = _tokenize(c.content)
            if not q_tokens or not c_tokens:
                score = 0.0
            else:
                overlap = len(q_tokens & c_tokens)
                score = overlap / max(len(q_tokens), 1)
            scored.append((c, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def name(self) -> str:
        return "token_overlap"


class BgeReranker(Reranker):
    """BGE-reranker-v2-m3 本地重排（Cross-Encoder）。

    依赖 sentence-transformers，懒加载。
    """

    def __init__(
        self,
        model: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "bge reranker 需要 sentence-transformers，请安装：pip install -e \".[embed]\""
            ) from e
        self._model_name = model
        self._ce = CrossEncoder(model, device=device)

    def rerank(self, query: str, chunks: list[Chunk],
               top_k: int) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        pairs = [[query, c.content] for c in chunks]
        scores = self._ce.predict(pairs).tolist()
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def name(self) -> str:
        return f"bge_reranker:{self._model_name}"


class CohereReranker(Reranker):
    """Cohere rerank API。依赖 cohere SDK，懒加载。"""

    def __init__(self, api_key: str, model: str = "rerank-english-v3.0") -> None:
        try:
            import cohere
        except ImportError as e:
            raise ImportError(
                "cohere reranker 需要 cohere SDK，请安装：pip install cohere"
            ) from e
        self._model = model
        self._client = cohere.Client(api_key=api_key)

    def rerank(self, query: str, chunks: list[Chunk],
               top_k: int) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        resp = self._client.rerank(
            model=self._model, query=query,
            documents=[c.content for c in chunks], top_n=top_k,
        )
        out: list[tuple[Chunk, float]] = []
        for r in resp.results:
            out.append((chunks[r.index], float(r.relevance_score)))
        return out

    def name(self) -> str:
        return f"cohere:{self._model}"


def build_reranker(provider: str | None, **kwargs) -> Reranker | None:
    """按 provider 名构造 reranker。None 或未知返回 None（不启用）。"""
    if not provider:
        return None
    p = provider.lower()
    if p == "token_overlap":
        return TokenOverlapReranker(top_k=kwargs.get("top_k", 20))
    if p == "bge_reranker_v2_m3":
        return BgeReranker(
            model=kwargs.get("model", "BAAI/bge-reranker-v2-m3"),
            device=kwargs.get("device", "cpu"),
        )
    if p == "cohere":
        if not kwargs.get("api_key"):
            raise ValueError("cohere reranker 需要 api_key")
        return CohereReranker(api_key=kwargs["api_key"], model=kwargs.get("model", "rerank-english-v3.0"))
    return None
