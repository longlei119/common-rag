"""检索过滤器：metadata + 权限 + 同源限流。

设计文档 §4 第 113 行 + §8 第 6 步：metadata filter + 权限 filter + 同源限流。
"""

from __future__ import annotations

from typing import Any

from standard_rag.core.types import Chunk, Query


def build_filters(query: Query) -> dict[str, Any]:
    """从 Query 构造 store 层过滤器：tenant_id + kb_id + access_groups + 自定义。"""
    filters: dict[str, Any] = {"tenant_id": query.tenant_id}
    if query.kb_ids:
        # 多 kb 取并集；store 层按 kb_id 单值过滤，这里取第一个简化
        filters["kb_id"] = query.kb_ids[0]
    if query.user_groups:
        filters["access_groups"] = query.user_groups
    filters.update(query.filters)
    return filters


def apply_same_doc_limit(chunks: list[Chunk], max_per_doc: int = 3) -> list[Chunk]:
    """同源限流：同一个 doc_id 下最多保留 max_per_doc 条 chunk。

    保留顺序：按输入顺序遍历，超出限额的跳过。
    """
    if max_per_doc <= 0:
        return list(chunks)
    counts: dict[str, int] = {}
    out: list[Chunk] = []
    for c in chunks:
        n = counts.get(c.doc_id, 0)
        if n < max_per_doc:
            out.append(c)
            counts[c.doc_id] = n + 1
    return out
