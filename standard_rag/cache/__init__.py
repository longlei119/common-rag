"""cache 子包：语义缓存（仅存 chunk_ids，不缓存答案）。

设计文档 §4 第 138-139 行 + §10 关键决策。
- key: tenant_id + kb_version + query_hash（exact 模式）
- value: chunk_ids 列表
- kb_version 升版 → 旧 key 自动失效
- 可选 semantic 模式：embedding 相似度 ≥ 阈值则命中
"""

from standard_rag.cache.semantic_cache import (
    InMemorySemanticCache,
    RedisSemanticCache,
    SemanticCache,
    build_cache,
)

__all__ = [
    "SemanticCache",
    "InMemorySemanticCache",
    "RedisSemanticCache",
    "build_cache",
]
