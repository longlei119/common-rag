"""cache/semantic_cache 测试。

设计文档 §4 第 138-139 行 + §10 关键决策（缓存仅存 chunk_ids，不缓存答案）。
"""

from __future__ import annotations

import pytest

from standard_rag.cache.semantic_cache import (
    InMemorySemanticCache,
    RedisSemanticCache,
    SemanticCache,
    build_cache,
)


def test_inmemory_is_semantic_cache():
    cache = InMemorySemanticCache()
    assert isinstance(cache, SemanticCache)


def test_inmemory_put_then_get_exact_match():
    """相同 query+tenant+kb_version 命中，返回 chunk_ids。"""
    cache = InMemorySemanticCache()
    cache.put(query="什么是 RAG", tenant_id="t1", kb_version=1, chunk_ids=["c1", "c2"])
    got = cache.get(query="什么是 RAG", tenant_id="t1", kb_version=1)
    assert got == ["c1", "c2"]


def test_inmemory_miss_on_different_query():
    cache = InMemorySemanticCache()
    cache.put(query="什么是 RAG", tenant_id="t1", kb_version=1, chunk_ids=["c1"])
    assert cache.get(query="什么是 embedding", tenant_id="t1", kb_version=1) is None


def test_inmemory_miss_on_different_tenant():
    """跨租户隔离（设计文档 §10 第 270 行）。"""
    cache = InMemorySemanticCache()
    cache.put(query="q", tenant_id="t1", kb_version=1, chunk_ids=["c1"])
    assert cache.get(query="q", tenant_id="t2", kb_version=1) is None


def test_inmemory_kb_version_invalidate():
    """kb_version 变化 → 旧缓存不再命中（设计文档 §10 第 276 行）。"""
    cache = InMemorySemanticCache()
    cache.put(query="q", tenant_id="t1", kb_version=1, chunk_ids=["c1"])
    assert cache.get(query="q", tenant_id="t1", kb_version=2) is None


def test_inmemory_semantic_match_by_embedding():
    """启用 embedding 相似度时，相近 query 命中。"""
    cache = InMemorySemanticCache(similarity_threshold=0.9)
    cache.put(
        query="什么是 RAG", tenant_id="t1", kb_version=1,
        chunk_ids=["c1"], embedding=[1.0, 0.0, 0.0],
    )
    # 完全相同方向 → cosine=1.0 ≥ 0.9 → 命中
    got = cache.get(
        query="RAG 是什么", tenant_id="t1", kb_version=1,
        embedding=[1.0, 0.0, 0.0],
    )
    assert got == ["c1"]


def test_inmemory_semantic_miss_below_threshold():
    cache = InMemorySemanticCache(similarity_threshold=0.9)
    cache.put(
        query="q1", tenant_id="t1", kb_version=1,
        chunk_ids=["c1"], embedding=[1.0, 0.0, 0.0],
    )
    # cosine(1,0,0 vs 0,1,0)=0 < 0.9 → 不命中
    assert cache.get(query="q2", tenant_id="t1", kb_version=1, embedding=[0.0, 1.0, 0.0]) is None


def test_inmemory_invalidate_tenant():
    cache = InMemorySemanticCache()
    cache.put(query="q", tenant_id="t1", kb_version=1, chunk_ids=["c1"])
    cache.put(query="q", tenant_id="t2", kb_version=1, chunk_ids=["c2"])
    cache.invalidate(tenant_id="t1")
    assert cache.get(query="q", tenant_id="t1", kb_version=1) is None
    assert cache.get(query="q", tenant_id="t2", kb_version=1) == ["c2"]


def test_inmemory_stats():
    cache = InMemorySemanticCache()
    cache.put(query="q1", tenant_id="t1", kb_version=1, chunk_ids=["c1"])
    cache.get(query="q1", tenant_id="t1", kb_version=1)  # hit
    cache.get(query="q2", tenant_id="t1", kb_version=1)  # miss
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["size"] == 1


def test_inmemory_clear():
    cache = InMemorySemanticCache()
    cache.put(query="q", tenant_id="t1", kb_version=1, chunk_ids=["c1"])
    cache.clear()
    assert cache.stats()["size"] == 0


def test_redis_lazy_import_without_redis_installed():
    """未安装 redis SDK 时，RedisSemanticCache 直接实例化抛 ImportError。"""
    with pytest.raises(ImportError, match="redis"):
        RedisSemanticCache(host="localhost", port=6379)


def test_build_cache_factory():
    """build_cache('memory') 返回 InMemorySemanticCache；unknown 返回 None。"""
    assert isinstance(build_cache("memory"), InMemorySemanticCache)
    assert build_cache("none") is None
    assert build_cache(None) is None
