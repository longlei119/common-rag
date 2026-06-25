"""内置 mini benchmark：无需下载，用于测试与快速冒烟。"""

from __future__ import annotations

from standard_rag.evaluate.benchmarks.base import BenchmarkDataset

_MINI_CORPUS = {
    "d_rag_001": "RAG（检索增强生成）是一种结合检索与生成的范式，通过向量库召回相关片段，再由 LLM 生成答案。",
    "d_rag_002": "LlamaIndex 是一个流行的 RAG 框架，提供 loader、node-parser、retriever 等组件。",
    "d_vec_001": "Milvus 是开源向量数据库，支持 HNSW、IVF-PQ 等索引，适合百万级以上规模。",
    "d_vec_002": "Chroma 是轻量向量库，适合小规模快速起步，单机部署。",
    "d_bm25_001": "BM25 是经典的关键词检索算法，基于词频与文档长度归一化打分。",
    "d_agent_001": "Agentic RAG 引入 ReAct 循环，让 Agent 自主规划检索、评估、改写，支持多跳推理。",
}

_MINI_QUERIES = {
    "q1": "什么是 RAG?",
    "q2": "LlamaIndex 是什么?",
    "q3": "Milvus 与 Chroma 区别?",
    "q4": "BM25 是什么?",
    "q5": "什么是 Agentic RAG?",
}

_MINI_QRELS = {
    "q1": ["d_rag_001"],
    "q2": ["d_rag_002"],
    "q3": ["d_vec_001", "d_vec_002"],
    "q4": ["d_bm25_001"],
    "q5": ["d_agent_001"],
}


class MiniBenchmark(BenchmarkDataset):
    name = "mini"

    def load(self):
        return dict(_MINI_CORPUS), dict(_MINI_QUERIES), dict(_MINI_QRELS)
