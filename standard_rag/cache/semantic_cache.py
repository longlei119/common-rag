"""语义缓存：仅存 chunk_ids（不缓存答案）。

设计文档 §4 第 138-139 行 + §10 第 64/270/276 行。
- key 含 tenant_id + kb_version → 跨租户隔离、kb_version 升版自动失效
- value 是 chunk_ids 列表（不缓存生成答案，避免文档更新一致性问题）
- 支持两种命中模式：
  - exact（默认）：query 字符串哈希精确匹配
  - semantic（可选）：传入 embedding，cosine ≥ threshold 即命中
- 后端：
  - InMemorySemanticCache：纯内存 dict，零依赖
  - RedisSemanticCache：redis SDK 懒加载；同接口
- 监听 IncrementalManager.bump：调用方负责在 kb_version 升版时调用 invalidate，
  或直接使用新 kb_version 作为 key（推荐做法，无需主动清缓存）
"""

from __future__ import annotations

import hashlib
import math
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


def _query_hash(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    chunk_ids: list[str]
    embedding: list[float] | None = None
    query: str = ""


class SemanticCache(ABC):
    """语义缓存接口。"""

    @abstractmethod
    def get(
        self,
        query: str,
        tenant_id: str,
        kb_version: int,
        embedding: list[float] | None = None,
    ) -> list[str] | None:
        """返回 chunk_ids 或 None。"""

    @abstractmethod
    def put(
        self,
        query: str,
        tenant_id: str,
        kb_version: int,
        chunk_ids: list[str],
        embedding: list[float] | None = None,
    ) -> None:
        """写入缓存。"""

    @abstractmethod
    def invalidate(self, tenant_id: str, kb_version: int | None = None) -> int:
        """失效指定租户（+kb_version）的缓存，返回清除条数。"""

    @abstractmethod
    def clear(self) -> None:
        """清空所有缓存。"""

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """命中率/大小统计。"""


class InMemorySemanticCache(SemanticCache):
    """纯内存语义缓存，线程安全。"""

    def __init__(self, similarity_threshold: float = 0.95) -> None:
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()
        # key: (tenant_id, kb_version) -> dict[query_hash -> _CacheEntry]
        self._store: dict[tuple[str, int], dict[str, _CacheEntry]] = defaultdict(dict)
        self._hits = 0
        self._misses = 0

    def _key(self, tenant_id: str, kb_version: int) -> tuple[str, int]:
        return (tenant_id, kb_version)

    def get(
        self,
        query: str,
        tenant_id: str,
        kb_version: int,
        embedding: list[float] | None = None,
    ) -> list[str] | None:
        qh = _query_hash(query)
        with self._lock:
            bucket = self._store.get(self._key(tenant_id, kb_version))
            if not bucket:
                self._misses += 1
                return None
            # 1) exact 匹配
            entry = bucket.get(qh)
            if entry is not None:
                self._hits += 1
                return list(entry.chunk_ids)
            # 2) semantic 匹配（仅当传入 embedding 且有缓存 embedding 时）
            if embedding is not None:
                best_sim = 0.0
                best_entry: _CacheEntry | None = None
                for e in bucket.values():
                    if e.embedding is None:
                        continue
                    sim = _cosine(embedding, e.embedding)
                    if sim > best_sim:
                        best_sim = sim
                        best_entry = e
                if best_entry is not None and best_sim >= self.similarity_threshold:
                    self._hits += 1
                    return list(best_entry.chunk_ids)
            self._misses += 1
            return None

    def put(
        self,
        query: str,
        tenant_id: str,
        kb_version: int,
        chunk_ids: list[str],
        embedding: list[float] | None = None,
    ) -> None:
        qh = _query_hash(query)
        entry = _CacheEntry(
            chunk_ids=list(chunk_ids),
            embedding=list(embedding) if embedding else None,
            query=query,
        )
        with self._lock:
            self._store[self._key(tenant_id, kb_version)][qh] = entry

    def invalidate(self, tenant_id: str, kb_version: int | None = None) -> int:
        with self._lock:
            if kb_version is None:
                # 清整个租户
                keys = [k for k in self._store if k[0] == tenant_id]
                n = sum(len(self._store[k]) for k in keys)
                for k in keys:
                    self._store.pop(k, None)
                return n
            k = self._key(tenant_id, kb_version)
            bucket = self._store.pop(k, None)
            return len(bucket) if bucket else 0

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            size = sum(len(b) for b in self._store.values())
            total = self._hits + self._misses
            return {
                "size": size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": (self._hits / total) if total else 0.0,
            }


class RedisSemanticCache(SemanticCache):
    """Redis 后端语义缓存（生产用）。

    依赖 redis SDK；未安装抛带安装提示的 ImportError。
    key 设计：
      stdrag:cache:{tenant_id}:{kb_version}:{query_hash} -> JSON(chunk_ids)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        prefix: str = "stdrag:cache",
        similarity_threshold: float = 0.95,
    ) -> None:
        try:
            import redis  # type: ignore
        except ImportError as e:
            raise ImportError(
                "RedisSemanticCache 需要 redis SDK，请安装：pip install redis"
            ) from e
        self._redis = redis.Redis(
            host=host, port=port, db=db, password=password,
            decode_responses=True,
        )
        self.prefix = prefix
        self.similarity_threshold = similarity_threshold
        self._hits = 0
        self._misses = 0

    def _k(self, tenant_id: str, kb_version: int, qh: str) -> str:
        return f"{self.prefix}:{tenant_id}:{kb_version}:{qh}"

    def get(
        self,
        query: str,
        tenant_id: str,
        kb_version: int,
        embedding: list[float] | None = None,
    ) -> list[str] | None:
        import json
        qh = _query_hash(query)
        key = self._k(tenant_id, kb_version, qh)
        raw = self._redis.get(key)
        if raw is not None:
            self._hits += 1
            return json.loads(raw)
        # semantic 模式略：生产场景需借助 Redis 向量索引（RediSearch），此处仅 exact
        self._misses += 1
        return None

    def put(
        self,
        query: str,
        tenant_id: str,
        kb_version: int,
        chunk_ids: list[str],
        embedding: list[float] | None = None,
    ) -> None:
        import json
        qh = _query_hash(query)
        key = self._k(tenant_id, kb_version, qh)
        self._redis.set(key, json.dumps(list(chunk_ids)))

    def invalidate(self, tenant_id: str, kb_version: int | None = None) -> int:
        if kb_version is None:
            pattern = f"{self.prefix}:{tenant_id}:*"
        else:
            pattern = f"{self.prefix}:{tenant_id}:{kb_version}:*"
        keys = list(self._redis.scan_iter(pattern))
        if keys:
            self._redis.delete(*keys)
        return len(keys)

    def clear(self) -> None:
        keys = list(self._redis.scan_iter(f"{self.prefix}:*"))
        if keys:
            self._redis.delete(*keys)
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": (self._hits / total) if total else 0.0,
        }


def build_cache(
    provider: str | None,
    **kwargs: Any,
) -> SemanticCache | None:
    """工厂：根据 provider 构建缓存。

    - "memory" / "inmemory" → InMemorySemanticCache
    - "redis" → RedisSemanticCache（需要 redis SDK）
    - "none" / None → 不启用缓存
    """
    if not provider or provider == "none":
        return None
    p = provider.lower()
    if p in ("memory", "inmemory"):
        return InMemorySemanticCache(**kwargs)
    if p == "redis":
        return RedisSemanticCache(**kwargs)
    return None
