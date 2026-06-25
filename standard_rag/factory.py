"""组件工厂：按 Settings 装配 Embedder / VectorStore / KeywordStore / LLM / Retriever。"""

from __future__ import annotations

from standard_rag.config import Settings
from standard_rag.core.interfaces import Embedder, KeywordStore, LLM, VectorStore
from standard_rag.embedders.hashing import HashingEmbedder
from standard_rag.llm.stub import StubLLM
from standard_rag.retrieval.hybrid import HybridRetriever
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
from standard_rag.stores.vector.inmemory import InMemoryVectorStore


def build_embedder(s: Settings) -> Embedder:
    p = s.embedder.provider.lower()
    if p == "hashing":
        return HashingEmbedder(dim=s.embedder.dim)
    # TODO: bge_m3 / openai / cohere / jina
    # 未知 provider 回退到 hashing（测试友好）
    return HashingEmbedder(dim=s.embedder.dim)


def build_vector_store(s: Settings) -> VectorStore:
    p = s.vector_store.provider.lower()
    if p in {"inmemory", "memory"}:
        return InMemoryVectorStore()
    # TODO: chroma / milvus
    return InMemoryVectorStore()


def build_keyword_store(s: Settings) -> KeywordStore:
    p = s.keyword_store.provider.lower()
    if p == "bm25":
        return InMemoryBM25Store(k1=s.keyword_store.k1, b=s.keyword_store.b)
    return InMemoryBM25Store(k1=s.keyword_store.k1, b=s.keyword_store.b)


def build_llm(s: Settings) -> LLM | None:
    if s.llm.provider is None:
        return None
    p = s.llm.provider.lower()
    if p == "stub":
        return StubLLM()
    # TODO: openai_compat / vllm / ollama
    return StubLLM()


def build_retriever(s: Settings, embedder: Embedder,
                    vector_store: VectorStore, keyword_store: KeywordStore) -> HybridRetriever:
    return HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        keyword_store=keyword_store,
        rrf_k=s.retrieval.rrf_k,
        mmr_lambda=s.retrieval.mmr_lambda,
        candidate_multiplier=s.retrieval.candidate_multiplier,
        use_mmr=s.retrieval.use_mmr,
    )
