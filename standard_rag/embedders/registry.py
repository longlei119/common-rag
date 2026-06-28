"""Embedder 注册表：provider 名 → 构造器。

设计文档 §4 第 99 行：网页可配的 provider 注册表。
统一构造入口，支持懒加载（重依赖按需 import），未知 provider 回退 hashing。
"""

from __future__ import annotations

from standard_rag.config import Settings
from standard_rag.core.interfaces import Embedder
from standard_rag.embedders.hashing import HashingEmbedder


def _build_hashing(s: Settings) -> Embedder:
    return HashingEmbedder(dim=s.embedder.dim)


def _build_bge_m3(s: Settings) -> Embedder:
    from standard_rag.embedders.local.bge_m3 import BgeM3Embedder
    return BgeM3Embedder(
        model=s.embedder.model or "BAAI/bge-m3",
        device=s.embedder.device,
    )


def _build_bge_small_zh(s: Settings) -> Embedder:
    from standard_rag.embedders.local.bge_small_zh import BgeSmallZhEmbedder
    return BgeSmallZhEmbedder(
        model=s.embedder.model or "BAAI/bge-small-zh-v1.5",
        device=s.embedder.device,
    )


def _build_openai(s: Settings) -> Embedder:
    from standard_rag.embedders.remote.openai import OpenAIEmbedder
    api_key = s.embedder.api_key.get_secret_value() if s.embedder.api_key else None
    return OpenAIEmbedder(
        model=s.embedder.model or "text-embedding-3-small",
        api_key=api_key,
        base_url=s.embedder.base_url,
    )


def _build_cohere(s: Settings) -> Embedder:
    from standard_rag.embedders.remote.cohere import CohereEmbedder
    api_key = s.embedder.api_key.get_secret_value() if s.embedder.api_key else None
    return CohereEmbedder(
        model=s.embedder.model or "embed-english-v3.0",
        api_key=api_key,
    )


def _build_jina(s: Settings) -> Embedder:
    from standard_rag.embedders.remote.jina import JinaEmbedder
    api_key = s.embedder.api_key.get_secret_value() if s.embedder.api_key else None
    return JinaEmbedder(
        model=s.embedder.model or "jina-embeddings-v3",
        api_key=api_key,
    )


def _build_doubao(s: Settings) -> Embedder:
    from standard_rag.embedders.remote.doubao import DoubaoEmbedder
    api_key = s.embedder.api_key.get_secret_value() if s.embedder.api_key else None
    return DoubaoEmbedder(
        api_key=api_key,
        base_url=s.embedder.base_url or "https://ark.cn-beijing.volces.com/api/v3",
        model=s.embedder.model or "doubao-embedding-vision-251215",
    )


EMBEDDER_REGISTRY: dict[str, callable] = {
    "hashing": _build_hashing,
    "bge_m3": _build_bge_m3,
    "bge_small_zh": _build_bge_small_zh,
    "openai": _build_openai,
    "cohere": _build_cohere,
    "jina": _build_jina,
    "doubao": _build_doubao,
}


def build_embedder(s: Settings) -> Embedder:
    """按 settings.embedder.provider 构造 embedder。未知 provider 回退 hashing。"""
    p = (s.embedder.provider or "").lower()
    builder = EMBEDDER_REGISTRY.get(p)
    if builder is None:
        return HashingEmbedder(dim=s.embedder.dim)
    return builder(s)
