"""embedders 全套测试：registry + bge_m3/remote 懒加载降级。"""

from __future__ import annotations

import pytest

from standard_rag.config import Settings
from standard_rag.embedders.hashing import HashingEmbedder
from standard_rag.embedders.registry import build_embedder, EMBEDDER_REGISTRY


def test_registry_contains_all_providers():
    """设计文档 §4 registry：网页可配的 provider 注册表。"""
    expected = {"hashing", "bge_m3", "openai", "cohere", "jina"}
    assert expected.issubset(set(EMBEDDER_REGISTRY.keys()))


def test_registry_build_hashing():
    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 64
    emb = build_embedder(s)
    assert isinstance(emb, HashingEmbedder)
    assert emb.dim() == 64
    # 能正常 embed
    vecs = emb.embed(["hello", "world"])
    assert len(vecs) == 2 and len(vecs[0]) == 64


def test_registry_unknown_provider_falls_back():
    """未知 provider 回退到 hashing（测试友好）。"""
    s = Settings()
    s.embedder.provider = "nonexistent"
    s.embedder.dim = 32
    emb = build_embedder(s)
    assert isinstance(emb, HashingEmbedder)


def test_bge_m3_lazy_import_error():
    """bge_m3 在 sentence-transformers 未安装时应抛清晰错误。"""
    s = Settings()
    s.embedder.provider = "bge_m3"
    try:
        import sentence_transformers  # noqa: F401
        pytest.skip("sentence-transformers 已安装，跳过降级测试")
    except ImportError:
        with pytest.raises(ImportError, match="sentence-transformers"):
            build_embedder(s)


def test_openai_remote_lazy_import_error():
    """openai embedder 在 openai SDK 未安装时应抛清晰错误。"""
    from pydantic import SecretStr
    s = Settings()
    s.embedder.provider = "openai"
    s.embedder.api_key = SecretStr("sk-test")
    try:
        import openai  # noqa: F401
        pytest.skip("openai SDK 已安装，跳过降级测试")
    except ImportError:
        with pytest.raises(ImportError, match="openai"):
            build_embedder(s)


def test_openai_remote_missing_api_key():
    """openai embedder 缺 api_key 应抛配置错误。"""
    s = Settings()
    s.embedder.provider = "openai"
    s.embedder.api_key = None
    try:
        import openai  # noqa: F401
        pytest.skip("openai SDK 已安装，跳过降级测试")
    except ImportError:
        pytest.skip("openai SDK 未安装，跳过")
    from standard_rag.embedders.remote.openai import OpenAIEmbedder
    with pytest.raises(ValueError, match="api_key"):
        OpenAIEmbedder(model="text-embedding-3-small", api_key=None)
