"""Chroma 向量库适配器。

设计文档 §4 第 104 行 + §3 向量库决策：Chroma 起步 / 小规模。
依赖 chromadb，懒加载；未安装时抛 ImportError 含安装提示。
实现 VectorStore 接口，与 InMemoryVectorStore 可互换。
"""

from __future__ import annotations

from typing import Any

from standard_rag.core.interfaces import VectorStore
from standard_rag.core.types import Chunk


class ChromaVectorStore(VectorStore):
    def __init__(
        self,
        collection_name: str = "stdrag_default",
        persist_path: str | None = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as e:
            raise ImportError(
                "chroma 向量库需要 chromadb，请安装：pip install -e \".[vector]\""
            ) from e
        client_kwargs: dict[str, Any] = {}
        if persist_path:
            client_kwargs["path"] = persist_path
        self._client = chromadb.PersistentClient(**client_kwargs) if persist_path \
            else chromadb.Client()
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        assert len(chunks) == len(vectors)
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.content for c in chunks],
            metadatas=[_chunk_meta(c) for c in chunks],
        )

    def search(self, query_vec: list[float], top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        where = _filters_to_where(filters)
        res = self._collection.query(
            query_embeddings=[list(query_vec)],
            n_results=top_k,
            where=where if where else None,
        )
        out: list[tuple[Chunk, float]] = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            chunk = _meta_to_chunk(cid, doc, meta)
            # chroma 默认返回 cosine distance（越小越相似），转相似度
            score = 1.0 - float(dist)
            out.append((chunk, score))
        return out

    def delete_by_doc(self, doc_id: str) -> int:
        before = self._collection.count()
        self._collection.delete(where={"doc_id": doc_id})
        after = self._collection.count()
        return before - after

    def get_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        res = self._collection.get(ids=list(chunk_ids))
        out: list[Chunk] = []
        ids = res.get("ids", []) if isinstance(res, dict) else []
        docs = res.get("documents", []) if isinstance(res, dict) else []
        metas = res.get("metadatas", []) if isinstance(res, dict) else []
        for cid, doc, meta in zip(ids, docs, metas):
            out.append(_meta_to_chunk(cid, doc or "", meta or {}))
        return out


def _chunk_meta(c: Chunk) -> dict[str, Any]:
    """chroma metadata 只支持 str/int/float/bool，序列化 list/dict。"""
    import json
    m = {
        "doc_id": c.doc_id,
        "tenant_id": c.tenant_id,
        "section": c.section or "",
        "is_table": int(c.is_table),
        "access_groups": json.dumps(c.access_groups, ensure_ascii=False),
        "meta": json.dumps(c.meta, ensure_ascii=False),
    }
    return m


def _meta_to_chunk(cid: str, doc: str, meta: dict[str, Any]) -> Chunk:
    import json
    return Chunk(
        chunk_id=cid,
        doc_id=meta.get("doc_id", ""),
        tenant_id=meta.get("tenant_id", "default"),
        content=doc or "",
        section=meta.get("section") or None,
        is_table=bool(meta.get("is_table", 0)),
        access_groups=json.loads(meta.get("access_groups") or "[]"),
        meta=json.loads(meta.get("meta") or "{}"),
    )


def _filters_to_where(filters: dict | None) -> dict[str, Any] | None:
    """把内部 filters 转成 chroma where 子句。"""
    if not filters:
        return None
    where: dict[str, Any] = {}
    for k, v in filters.items():
        if k == "tenant_id":
            where["tenant_id"] = v
        elif k == "doc_id":
            where["doc_id"] = v
        elif k == "kb_id":
            # kb_id 在 meta 里，chroma 不支持嵌套查询，这里跳过（生产用 Milvus）
            continue
    return where or None
