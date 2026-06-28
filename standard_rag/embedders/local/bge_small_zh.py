"""BGE-small-zh 本地 embedder（512维）。

用于测试和轻量场景，比 BGE-M3 更小更快。
"""

from __future__ import annotations

from standard_rag.core.interfaces import Embedder


class BgeSmallZhEmbedder(Embedder):
    def __init__(
        self,
        model: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "bge_small_zh embedder 需要 sentence-transformers，请安装：pip install -e \".[embed]\""
            ) from e
        self._model_name = model
        self._device = device
        self._normalize = normalize_embeddings
        self._model = SentenceTransformer(model, device=device)
        self._dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts, normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vecs]

    def dim(self) -> int:
        return self._dim

    def name(self) -> str:
        return f"bge_small_zh:{self._model_name}"