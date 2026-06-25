"""Elasticsearch 关键词检索适配器。

设计文档 §4 第 107 行：规模化 BM25 替代方案。
依赖 elasticsearch SDK，懒加载；未安装时抛 ImportError。
"""

from __future__ import annotations

from typing import Any

from standard_rag.core.interfaces import KeywordStore
from standard_rag.core.types import Chunk


class ElasticsearchKeywordStore(KeywordStore):
    def __init__(
        self,
        index_prefix: str = "stdrag_",
        hosts: list[str] | None = None,
    ) -> None:
        try:
            from elasticsearch import Elasticsearch
        except ImportError as e:
            raise ImportError(
                "elasticsearch 关键词库需要 elasticsearch SDK，请安装：pip install elasticsearch"
            ) from e
        self._prefix = index_prefix
        self._client = Elasticsearch(hosts or ["http://localhost:9200"])
        self._ensure_index()

    def _index_name(self) -> str:
        return f"{self._prefix}chunks"

    def _ensure_index(self) -> None:
        if not self._client.indices.exists(index=self._index_name()):
            self._client.indices.create(
                index=self._index_name(),
                body={
                    "mappings": {
                        "properties": {
                            "content": {"type": "text", "analyzer": "standard"},
                            "doc_id": {"type": "keyword"},
                            "tenant_id": {"type": "keyword"},
                            "chunk_id": {"type": "keyword"},
                            "section": {"type": "keyword"},
                        }
                    }
                },
            )

    def upsert(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            self._client.index(
                index=self._index_name(),
                id=c.chunk_id,
                body={
                    "content": c.content,
                    "doc_id": c.doc_id,
                    "tenant_id": c.tenant_id,
                    "chunk_id": c.chunk_id,
                    "section": c.section or "",
                },
                refresh=False,
            )

    def search(self, query: str, top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        must = [{"match": {"content": query}}]
        flt = _build_filter(filters)
        body: dict[str, Any] = {"query": {"bool": {"must": must, **flt}}, "size": top_k}
        res = self._client.search(index=self._index_name(), body=body)
        out: list[tuple[Chunk, float]] = []
        for hit in res["hits"]["hits"]:
            src = hit["_source"]
            chunk = Chunk(
                chunk_id=src["chunk_id"], doc_id=src["doc_id"],
                tenant_id=src["tenant_id"], content=src["content"],
                section=src.get("section"),
            )
            out.append((chunk, float(hit["_score"])))
        return out

    def delete_by_doc(self, doc_id: str) -> int:
        body = {"query": {"term": {"doc_id": doc_id}}}
        res = self._client.delete_by_query(
            index=self._index_name(), body=body, refresh=True,
        )
        return res.get("deleted", 0)


def _build_filter(filters: dict | None) -> dict[str, Any]:
    if not filters:
        return {}
    terms: list[dict] = []
    for k, v in filters.items():
        if k in {"tenant_id", "doc_id"}:
            terms.append({"term": {k: v}})
    return {"filter": terms} if terms else {}
