"""Cohere embed-v3 API。

设计文档 §4 第 97 行。依赖 cohere SDK，懒加载。
"""

from __future__ import annotations

from standard_rag.core.interfaces import Embedder


class CohereEmbedder(Embedder):
    def __init__(
        self,
        model: str = "embed-english-v3.0",
        api_key: str | None = None,
        input_type: str = "search_document",
    ) -> None:
        if not api_key:
            raise ValueError("cohere embedder 需要 api_key（config.embedder.api_key）")
        try:
            import cohere
        except ImportError as e:
            raise ImportError(
                "cohere embedder 需要 cohere SDK，请安装：pip install cohere"
            ) from e
        self._model = model
        self._input_type = input_type
        self._client = cohere.Client(api_key=api_key)
        self._dim: int | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embed(
            texts=texts, model=self._model, input_type=self._input_type,
        )
        self._dim = len(resp.embeddings[0])
        return [list(v) for v in resp.embeddings]

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed(["probe"])[0])
        return self._dim

    def name(self) -> str:
        return f"cohere:{self._model}"
