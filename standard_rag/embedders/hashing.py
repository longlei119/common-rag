"""哈希 Embedder：确定性、零依赖，仅用于测试与小规模 demo。

生产环境应使用 BGE-M3 / OpenAI 等真实模型。
"""

from __future__ import annotations

import hashlib

from standard_rag.core.interfaces import Embedder


class HashingEmbedder(Embedder):
    """对文本做 SHA1 哈希 → 映射到 dim 维向量。"""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            h = hashlib.sha1(t.encode("utf-8")).digest()
            # 重复 hash 以填满 dim
            buf = (h * ((self._dim // len(h)) + 1))[:self._dim]
            vec = [(b - 128) / 128.0 for b in buf]
            out.append(vec)
        return out

    def dim(self) -> int:
        return self._dim

    def name(self) -> str:
        return "hashing"
