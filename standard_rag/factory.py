"""组件工厂：按 Settings 装配 Embedder / VectorStore / KeywordStore / LLM / Retriever。"""

from __future__ import annotations

from standard_rag.config import Settings
from standard_rag.core.interfaces import Embedder, KeywordStore, LLM, Reranker, VectorStore
from standard_rag.embedders.registry import build_embedder as _build_embedder
from standard_rag.llm.stub import StubLLM
from standard_rag.retrieval.hybrid import HybridRetriever
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
from standard_rag.stores.vector.inmemory import InMemoryVectorStore


def build_embedder(s: Settings) -> Embedder:
    return _build_embedder(s)


def build_vector_store(s: Settings) -> VectorStore:
    p = s.vector_store.provider.lower()
    # 优先使用 collection_name，否则用 prefix + default
    collection = s.vector_store.collection_name or f"{s.vector_store.collection_prefix}default"
    if p in {"inmemory", "memory"}:
        return InMemoryVectorStore()
    if p == "chroma":
        from standard_rag.stores.vector.chroma import ChromaVectorStore
        return ChromaVectorStore(
            collection_name=collection,
            persist_path=s.vector_store.uri or None,
        )
    if p == "milvus":
        from standard_rag.stores.vector.milvus import MilvusVectorStore
        return MilvusVectorStore(
            uri=s.vector_store.uri or "localhost:19530",
            token=s.vector_store.token.get_secret_value() if s.vector_store.token else None,
            collection_name=collection,
            dim=s.embedder.dim,
        )
    # 不允许降级到内存模式，必须明确配置
    raise ValueError(
        f"未知的向量库 provider: {p}\n"
        f"支持的 provider: inmemory, chroma, milvus\n"
        f"请在配置文件中明确指定 vector_store.provider"
    )


def build_keyword_store(s: Settings) -> KeywordStore:
    p = s.keyword_store.provider.lower()
    if p == "bm25":
        return InMemoryBM25Store(k1=s.keyword_store.k1, b=s.keyword_store.b)
    if p == "elasticsearch":
        from standard_rag.stores.keyword.elasticsearch import ElasticsearchKeywordStore
        hosts = [s.keyword_store.uri] if s.keyword_store.uri else None
        return ElasticsearchKeywordStore(index_prefix=s.vector_store.collection_prefix, hosts=hosts)
    raise ValueError(
        f"未知的关键词库 provider: {p}\n"
        f"支持的 provider: bm25, elasticsearch\n"
        f"请在配置文件中明确指定 keyword_store.provider"
    )


def build_llm(s: Settings) -> LLM | None:
    if s.llm.provider is None:
        return None
    p = s.llm.provider.lower()
    if p == "stub":
        return StubLLM()
    if p == "doubao":
        from standard_rag.llm.doubao import DoubaoLLM
        api_key = s.llm.api_key.get_secret_value() if s.llm.api_key else None
        return DoubaoLLM(
            model=s.llm.model or "doubao-pro-32k",
            base_url=s.llm.base_url or "https://ark.cn-beijing.volces.com/api/v3",
            api_key=api_key,
        )
    if p in {"openai_compat", "openai"}:
        from standard_rag.llm.openai_compat import OpenAICompatLLM
        api_key = s.llm.api_key.get_secret_value() if s.llm.api_key else None
        return OpenAICompatLLM(
            model=s.llm.model or "gpt-4",
            base_url=s.llm.base_url or "https://api.openai.com/v1",
            api_key=api_key,
        )
    raise ValueError(
        f"未知的 LLM provider: {p}\n"
        f"支持的 provider: stub, doubao, openai_compat, openai\n"
        f"如不需要 LLM，请设置 llm.provider: null"
    )


def build_reranker_from_config(s: Settings) -> Reranker | None:
    """按 settings.reranker.provider 构造 reranker。None 或构造失败返回 None。"""
    p = s.reranker.provider
    if not p:
        return None
    kwargs: dict = {"top_k": s.reranker.top_k}
    if s.reranker.model:
        kwargs["model"] = s.reranker.model
    if s.reranker.api_key:
        kwargs["api_key"] = s.reranker.api_key.get_secret_value()
    try:
        from standard_rag.retrieval.reranker import build_reranker
        return build_reranker(p, **kwargs)
    except (ImportError, ValueError):
        # 依赖未安装或缺 api_key 时降级为不启用
        return None


def build_cache_from_config(s: Settings):
    """按 settings.cache.provider 构建语义缓存。"""
    p = s.cache.provider
    if not p or p == "none":
        return None
    if p.lower() in ("memory", "inmemory"):
        from standard_rag.cache.semantic_cache import InMemorySemanticCache
        return InMemorySemanticCache(similarity_threshold=s.cache.similarity_threshold)
    if p.lower() == "redis":
        try:
            from standard_rag.cache.semantic_cache import RedisSemanticCache
            return RedisSemanticCache(
                host=s.cache.redis_host, port=s.cache.redis_port,
                db=s.cache.redis_db, password=s.cache.redis_password,
                similarity_threshold=s.cache.similarity_threshold,
            )
        except ImportError:
            return None
    return None


def build_retriever(
    s: Settings,
    embedder: Embedder,
    vector_store: VectorStore,
    keyword_store: KeywordStore,
    *,
    cache=None,
    incremental=None,
) -> HybridRetriever:
    return HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        keyword_store=keyword_store,
        rrf_k=s.retrieval.rrf_k,
        use_rrf=s.retrieval.use_rrf,
        mmr_lambda=s.retrieval.mmr_lambda,
        candidate_multiplier=s.retrieval.candidate_multiplier,
        use_mmr=s.retrieval.use_mmr,
        reranker=build_reranker_from_config(s),
        cache=cache,
        incremental=incremental,
    )
