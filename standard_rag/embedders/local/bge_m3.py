"""BGE-M3 本地 embedder（中英混合 + 原生 sparse）。

设计文档 §4 第 93 行 + §3 Embedding 决策：默认本地 BGE-M3，零外网依赖。
依赖 sentence-transformers，懒加载；未安装时抛 ImportError 含安装提示。
"""

from __future__ import annotations

from standard_rag.core.interfaces import Embedder


class BgeM3Embedder(Embedder):
    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "bge_m3 embedder 需要 sentence-transformers，请安装：pip install -e \".[embed]\""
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
        return f"bge_m3:{self._model_name}"
