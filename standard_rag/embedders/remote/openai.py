"""OpenAI embedding API（兼容 OpenAI 接口的 provider，含 vLLM/OLLAMA 等）。

设计文档 §4 第 96 行 + §3 Embedding 决策：可网页切换外网 provider。
依赖 openai SDK，懒加载；未安装时抛 ImportError；缺 api_key 抛 ValueError。
"""

from __future__ import annotations

from standard_rag.core.interfaces import Embedder


class OpenAIEmbedder(Embedder):
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        dim: int | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("openai embedder 需要 api_key（config.embedder.api_key）")
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "openai embedder 需要 openai SDK，请安装：pip install -e \".[llm]\""
            ) from e
        self._model = model
        self._dim = dim
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed(["probe"])[0])
        return self._dim

    def name(self) -> str:
        return f"openai:{self._model}"
