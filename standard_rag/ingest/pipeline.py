"""入库流水线：load → chunk → embed → upsert（向量库 + 关键词库）。

支持增量更新：同 doc_id 先删后灌。
"""

from __future__ import annotations

from dataclasses import dataclass

from standard_rag.chunkers.router import ChunkerRouter
from standard_rag.core.interfaces import Embedder, KeywordStore, VectorStore
from standard_rag.core.types import Chunk
from standard_rag.loaders.router import LoaderRouter


@dataclass
class IngestResult:
    doc_id: str
    source: str
    chunk_count: int
    tenant_id: str


class IngestPipeline:
    """编排 loader → chunker → embedder → stores。"""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        loader_router: LoaderRouter | None = None,
        chunker_router: ChunkerRouter | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.loaders = loader_router or LoaderRouter()
        self.chunkers = chunker_router or ChunkerRouter(
            chunk_size=chunk_size, overlap=chunk_overlap,
        )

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

    def ingest_document(self, doc) -> IngestResult:
        # 增量更新：先删同 doc_id 的旧 chunks
        self.vector_store.delete_by_doc(doc.doc_id)
        self.keyword_store.delete_by_doc(doc.doc_id)

        chunks = self.chunkers.chunk(doc)
        if not chunks:
            return IngestResult(doc_id=doc.doc_id, source=doc.source, chunk_count=0, tenant_id=doc.tenant_id)

        vectors = self.embedder.embed([c.content for c in chunks])
        self.vector_store.upsert(chunks, vectors)
        self.keyword_store.upsert(chunks)
        return IngestResult(
            doc_id=doc.doc_id, source=doc.source,
            chunk_count=len(chunks), tenant_id=doc.tenant_id,
        )

    def delete_doc(self, doc_id: str) -> int:
        n1 = self.vector_store.delete_by_doc(doc_id)
        n2 = self.keyword_store.delete_by_doc(doc_id)
        return max(n1, n2)
