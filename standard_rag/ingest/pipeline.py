"""入库流水线：解析 → 清洗 → 去重 → 切分 → 向量化 → 入库。

设计文档 §4 第 119-120 行 + §11 增量更新。
支持：clean（文本清洗）、dedup（精确+近似去重）、kb_version bump（缓存失效）。
"""

from __future__ import annotations

from dataclasses import dataclass

from standard_rag.chunkers.router import ChunkerRouter
from standard_rag.core.interfaces import Embedder, KeywordStore, VectorStore
from standard_rag.core.types import Chunk, Document
from standard_rag.ingest.clean import clean_text, strip_boilerplate, strip_repeated_headers
from standard_rag.ingest.dedup import Deduplicator, DedupResult
from standard_rag.ingest.incremental import IncrementalManager
from standard_rag.loaders.router import LoaderRouter
from standard_rag.stores.meta.sqlite import SQLiteMetaStore


@dataclass
class IngestResult:
    doc_id: str
    source: str
    chunk_count: int
    tenant_id: str
    skipped_duplicate: bool = False
    duplicate_of: str | None = None


class IngestPipeline:
    """编排 loader → clean → dedup → chunker → embedder → stores。"""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        meta_store: "SQLiteMetaStore | None" = None,
        loader_router: LoaderRouter | None = None,
        chunker_router: ChunkerRouter | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        clean: bool = True,
        deduplicator: Deduplicator | None = None,
        incremental: IncrementalManager | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.meta_store = meta_store
        self.loaders = loader_router or LoaderRouter()
        self.chunkers = chunker_router or ChunkerRouter(
            chunk_size=chunk_size, overlap=chunk_overlap,
        )
        self.clean = clean
        self.deduplicator = deduplicator
        self.incremental = incremental

    def ingest_source(
        self,
        source: str,
        tenant_id: str = "default",
        access_groups: list[str] | None = None,
        meta: dict | None = None,
    ) -> IngestResult:
        doc = self.loaders.load(source, tenant_id=tenant_id, access_groups=access_groups or [])
        if meta:
            doc.meta.update(meta)
        return self.ingest_document(doc)

    def ingest_document(self, doc: Document) -> IngestResult:
        # 清洗
        if self.clean and doc.content:
            doc.content = clean_text(doc.content)
            doc.content = strip_boilerplate(doc.content)
            doc.content = strip_repeated_headers(doc.content)

        # 去重
        if self.deduplicator is not None:
            result = self.deduplicator.check_and_add(doc.doc_id, doc.content or "")
            if result.is_duplicate:
                return IngestResult(
                    doc_id=doc.doc_id, source=doc.source, chunk_count=0,
                    tenant_id=doc.tenant_id, skipped_duplicate=True,
                    duplicate_of=result.duplicate_of,
                )

        # 增量更新：先删同 doc_id 的旧 chunks
        self.vector_store.delete_by_doc(doc.doc_id)
        self.keyword_store.delete_by_doc(doc.doc_id)
        if self.meta_store is not None:
            self.meta_store.delete_doc(doc.doc_id)

        chunks = self.chunkers.chunk(doc)
        if not chunks:
            return IngestResult(doc_id=doc.doc_id, source=doc.source, chunk_count=0, tenant_id=doc.tenant_id)

        vectors = self.embedder.embed([c.content for c in chunks])
        self.vector_store.upsert(chunks, vectors)
        self.keyword_store.upsert(chunks)

        # 写入 SQLite 元数据（文档列表 + chunks）
        if self.meta_store is not None:
            self.meta_store.upsert_doc(doc)
            self.meta_store.upsert_chunks(chunks)

        # kb_version bump（缓存失效信号）
        if self.incremental is not None:
            kb_id = doc.meta.get("kb_id", "default")
            self.incremental.bump(kb_id)

        return IngestResult(
            doc_id=doc.doc_id, source=doc.source,
            chunk_count=len(chunks), tenant_id=doc.tenant_id,
        )

    def delete_doc(self, doc_id: str) -> int:
        n1 = self.vector_store.delete_by_doc(doc_id)
        n2 = self.keyword_store.delete_by_doc(doc_id)
        n3 = 0
        if self.meta_store is not None:
            n3 = self.meta_store.delete_doc(doc_id)
        if self.incremental is not None:
            self.incremental.bump("default")
        return max(n1, n2, n3)
