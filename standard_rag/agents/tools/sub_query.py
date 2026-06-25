"""SubQueryTool：多子查询并行检索 + 去重合并。

设计文档 §4 第 118 行，对应 AgenticRAG 中"复杂问题拆分为子查询"的能力。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from standard_rag.agents.tools.base import Tool, ToolResult
from standard_rag.core.types import Query, RetrievalResult
from standard_rag.retrieval.hybrid import HybridRetriever


class SubQueryTool(Tool):
    """对多个子查询并行调用 retriever，按 chunk_id 去重合并。"""

    def __init__(
        self,
        retriever: HybridRetriever,
        max_workers: int = 4,
    ) -> None:
        self.retriever = retriever
        self.max_workers = max_workers

    @property
    def name(self) -> str:
        return "sub_query"

    def run(
        self,
        query: Query | None = None,
        sub_queries: list[str] | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if query is None or not sub_queries:
            return ToolResult(tool=self.name, detail="error: 缺少 query 或 sub_queries 参数")
        if not isinstance(sub_queries, list):
            return ToolResult(tool=self.name, detail="error: sub_queries 必须是列表")

        def _sub_retrieve(sub_q: str) -> list[RetrievalResult]:
            sub = Query(
                query=sub_q,
                tenant_id=query.tenant_id,
                top_k=query.top_k,
                kb_ids=query.kb_ids,
                user_groups=query.user_groups,
                filters=query.filters,
                mode="advanced",
            )
            try:
                return self.retriever.retrieve(sub)
            except Exception:
                return []

        try:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(sub_queries) or 1)) as ex:
                lists = list(ex.map(_sub_retrieve, sub_queries))
        except Exception as e:
            return ToolResult(tool=self.name, detail=f"error: 并行检索失败: {e}")

        # 按 chunk_id 去重，保留首次出现顺序与最高分
        merged: dict[str, RetrievalResult] = {}
        for sub_q, hits in zip(sub_queries, lists):
            for r in hits:
                if r.chunk is None:
                    continue
                cid = r.chunk.chunk_id
                if cid not in merged or r.score > merged[cid].score:
                    merged[cid] = r
        results = list(merged.values())
        return ToolResult(
            tool=self.name,
            detail=f"合并 {len(sub_queries)} 个子查询 → 去重后 {len(results)} 条",
            results=results,
            extra={"sub_queries": sub_queries},
        )
