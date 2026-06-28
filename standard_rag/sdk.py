"""RAGClient：高层 SDK API。"""

from __future__ import annotations

from pathlib import Path

from standard_rag.agents.agentic import AgenticRAG, AgenticResult
from standard_rag.config import Settings
from standard_rag.core.interfaces import Embedder, KeywordStore, LLM, VectorStore
from standard_rag.core.types import Query, RetrievalResult
from standard_rag.factory import (
    build_cache_from_config,
    build_embedder,
    build_keyword_store,
    build_llm,
    build_retriever,
    build_vector_store,
)
from standard_rag.generation.answerer import Answerer
from standard_rag.ingest.incremental import IncrementalManager
from standard_rag.ingest.pipeline import IngestPipeline, IngestResult
from standard_rag.observability.metrics import MetricsCollector
from standard_rag.observability.tracing import Tracer, get_tracer
from standard_rag.retrieval.hybrid import HybridRetriever
from standard_rag.stores.meta.sqlite import SQLiteMetaStore
from standard_rag.stores.meta.mysql import MySQLMetaStore


class RAGClient:
    """一行 API 调用 RAG 全流程。

    ```python
    rag = RAGClient.from_config_file("config.yaml")
    rag.ingest("doc.md", tenant_id="t1")
    results = rag.retrieve("问题", tenant_id="t1")
    answer = rag.answer("问题", tenant_id="t1", mode="auto")
    ```
    """

    def __init__(self, settings: Settings | None = None, meta_store_path: str | None = None) -> None:
        self.settings = settings or Settings()
        self.embedder: Embedder = build_embedder(self.settings)
        self.vector_store: VectorStore = build_vector_store(self.settings)
        self.keyword_store: KeywordStore = build_keyword_store(self.settings)
        self.llm: LLM | None = build_llm(self.settings)
        self.incremental = IncrementalManager()
        self.metrics: MetricsCollector = MetricsCollector()
        self.tracer: Tracer = get_tracer()
        self.cache = build_cache_from_config(self.settings)
        # 根据配置初始化数据库存储
        if self.settings.database.provider == "mysql":
            self.meta_store = MySQLMetaStore(
                host=self.settings.database.host,
                port=self.settings.database.port,
                user=self.settings.database.user,
                password=self.settings.database.password,
                database=self.settings.database.database,
            )
        else:
            db_path = meta_store_path or self.settings.database.path or str(Path(self.settings.ingest.upload_dir).parent / "meta.db")
            self.meta_store = SQLiteMetaStore(db_path)
        # 从数据库加载 chunks 到 BM25（内存关键词索引）
        self._load_chunks_to_keyword_store()
        self.ingest_pipeline: IngestPipeline = IngestPipeline(
            embedder=self.embedder,
            vector_store=self.vector_store,
            keyword_store=self.keyword_store,
            meta_store=self.meta_store,
            chunk_size=self.settings.ingest.chunk_size,
            chunk_overlap=self.settings.ingest.chunk_overlap,
            incremental=self.incremental,
        )
        self.retriever: HybridRetriever = build_retriever(
            self.settings, self.embedder, self.vector_store, self.keyword_store,
            cache=self.cache, incremental=self.incremental,
        )
        self.answerer: Answerer | None = (
            Answerer(llm=self.llm) if self.llm is not None else None
        )
        self.agentic: AgenticRAG | None = (
            AgenticRAG(
                retriever=self.retriever, llm=self.llm,
                max_steps=self.settings.agent.max_steps,
                conf_thresh=self.settings.agent.conf_thresh,
            )
            if self.llm is not None else None
        )

    def _load_chunks_to_keyword_store(self) -> None:
        """启动时从数据库加载所有 chunks 到 BM25 索引。"""
        from standard_rag.core.types import Chunk
        # 分批加载避免内存溢出
        batch_size = 1000
        offset = 0
        total_loaded = 0
        while True:
            chunks_data = self.meta_store.list_chunks_batch(limit=batch_size, offset=offset)
            if not chunks_data:
                break
            chunks = [
                Chunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    tenant_id=c.get("tenant_id", "default"),
                    content=c.get("content", ""),
                    section=c.get("section"),
                    meta=c.get("meta", {}),
                )
                for c in chunks_data
            ]
            self.keyword_store.upsert(chunks)
            total_loaded += len(chunks)
            offset += batch_size
        if total_loaded > 0:
            print(f"Loaded {total_loaded} chunks to keyword store (BM25)")

    @classmethod
    def from_config_file(cls, path: str) -> "RAGClient":
        return cls(Settings.from_yaml_file(path))

    def reload_components(self) -> None:
        """根据当前 settings 重新加载组件（LLM、embedder、retriever 等）。"""
        # 重新加载 embedder
        self.embedder = build_embedder(self.settings)
        # 重新加载 LLM
        self.llm = build_llm(self.settings)
        # 重新加载 retriever（依赖 embedder）
        self.retriever = build_retriever(
            self.settings, self.embedder, self.vector_store, self.keyword_store,
            cache=self.cache, incremental=self.incremental,
        )
        # 重新加载 answerer 和 agentic
        self.answerer = Answerer(llm=self.llm) if self.llm is not None else None
        self.agentic = AgenticRAG(
            retriever=self.retriever, llm=self.llm,
            max_steps=self.settings.agent.max_steps,
            conf_thresh=self.settings.agent.conf_thresh,
        ) if self.llm is not None else None

    @classmethod
    def from_yaml(cls, yaml_str: str) -> "RAGClient":
        return cls(Settings.from_yaml(yaml_str))

    def ingest(
        self,
        source: str,
        tenant_id: str | None = None,
        access_groups: list[str] | None = None,
        meta: dict | None = None,
    ) -> IngestResult:
        tenant = tenant_id or self.settings.tenant.default
        res = self.ingest_pipeline.ingest_source(
            source, tenant_id=tenant, access_groups=access_groups, meta=meta,
        )
        self.metrics.record_ingest(res)
        return res

    def retrieve(
        self,
        query: str,
        tenant_id: str | None = None,
        top_k: int | None = None,
        kb_ids: list[str] | None = None,
        user_groups: list[str] | None = None,
        filters: dict | None = None,
        use_mmr: bool | None = None,
        use_cache: bool | None = None,
    ) -> list[RetrievalResult]:
        q = Query(
            query=query,
            tenant_id=tenant_id or self.settings.tenant.default,
            top_k=top_k or self.settings.retrieval.top_k,
            kb_ids=kb_ids or [],
            user_groups=user_groups or [],
            filters=filters or {},
            use_mmr=use_mmr,
            use_cache=use_cache,
        )
        import time as _t
        t0 = _t.perf_counter()
        results = self.retriever.retrieve(q)
        latency_ms = (_t.perf_counter() - t0) * 1000.0
        self.metrics.record_query(
            query=query, latency_ms=latency_ms, retrieved_count=len(results),
            tenant_id=q.tenant_id, user_groups=q.user_groups, mode="advanced",
            retrieved_chunk_ids=[r.chunk.chunk_id for r in results if r.chunk],
            scores=[r.score for r in results],
            cache_hit=getattr(self.retriever, "last_cache_hit", False),
        )
        return results

    def answer(
        self,
        query: str,
        tenant_id: str | None = None,
        top_k: int | None = None,
        kb_ids: list[str] | None = None,
        user_groups: list[str] | None = None,
        mode: str = "auto",
        use_mmr: bool | None = None,
        return_trace: bool = False,
    ):
        """生成答案。mode: auto | advanced | agentic。

        return_trace=False 返回 str；True 返回 (answer, AgenticResult)。
        """
        if self.agentic is None:
            raise RuntimeError("LLM 未配置，无法生成答案；请在 config.llm.provider 设置")
        q = Query(
            query=query,
            tenant_id=tenant_id or self.settings.tenant.default,
            top_k=top_k or self.settings.retrieval.top_k,
            kb_ids=kb_ids or [],
            user_groups=user_groups or [],
            mode=mode,
            use_mmr=use_mmr,
        )
        result = self.agentic.run(q)
        self.metrics.record_query(
            query=query, latency_ms=0.0, retrieved_count=len(result.results),
            tenant_id=q.tenant_id, user_groups=q.user_groups, mode=mode,
            steps=len(result.trace),
            retrieved_chunk_ids=[r.chunk.chunk_id for r in result.results if r.chunk],
            recall_metrics={"confidence": result.confidence},
        )
        if return_trace:
            return result.answer, result
        return result.answer

    def delete_doc(self, doc_id: str) -> int:
        return self.ingest_pipeline.delete_doc(doc_id)
