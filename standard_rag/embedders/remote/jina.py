"""Jina embeddings-v3 API。

设计文档 §4 第 98 行。依赖 requests，懒加载。
"""

from __future__ import annotations

from standard_rag.core.interfaces import Embedder


class JinaEmbedder(Embedder):
    API_URL = "https://api.jina.ai/v1/embeddings"

    def __init__(
        self,
        model: str = "jina-embeddings-v3",
        api_key: str | None = None,
        dim: int | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("jina embedder 需要 api_key（config.embedder.api_key）")
        try:
            import requests
        except ImportError as e:
            raise ImportError(
                "jina embedder 需要 requests，请安装：pip install requests"
            ) from e
        self._model = model
        self._api_key = api_key
        self._dim = dim
        self._requests = requests

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._requests.post(
            self.API_URL,
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            json={"model": self._model, "input": texts},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        out = [list(d["embedding"]) for d in data]
        if self._dim is None and out:
            self._dim = len(out[0])
        return out

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed(["probe"])[0])
        return self._dim

    def name(self) -> str:
        return f"jina:{self._model}"
