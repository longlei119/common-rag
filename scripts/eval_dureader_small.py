"""运行 DuReader 检索评估测试。

用法:
    python scripts/eval_dureader_small.py

评估已灌入的 5000 篇文档的检索效果。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.core.types import Query
from standard_rag.embedders.remote.openai import OpenAIEmbedder
from standard_rag.retrieval.hybrid import HybridRetriever
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
from standard_rag.stores.meta.sqlite import SQLiteMetaStore
from standard_rag.stores.vector.milvus import MilvusVectorStore

# Doubao API 配置
DOUBAO_API_KEY = "ark-bfd15cc4-93a8-4787-8617-5b34ce31516c-1f88a"
DOUBAO_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DOUBAO_MODEL = "doubao-embedding-vision-251215"


class DoubaoEmbedder:
    """Doubao 多模态 Embedding API。"""

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._dim = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx
        import asyncio

        async def _embed_one(client, text):
            resp = await client.post(
                f"{self.base_url}/embeddings/multimodal",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "encoding_format": "float",
                    "input": [{"type": "text", "text": text}],
                },
                timeout=60,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"API 失败: {resp.status_code} {resp.text}")
            return resp.json()["data"]["embedding"]

        async def _embed_batch(texts):
            import httpx
            async with httpx.AsyncClient() as client:
                tasks = [_embed_one(client, t) for t in texts]
                return await asyncio.gather(*tasks)

        return asyncio.run(_embed_batch(texts))

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed(["probe"])[0])
        return self._dim


def load_dureader_test_data():
    """加载 DuReader 测试数据。"""
    cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"

    # 加载 queries
    queries = {}
    with open(cache_dir / "queries.jsonl", 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            queries[item["_id"]] = item["text"]

    # 加载 qrels
    qrels = {}
    qrels_dir = cache_dir / "qrels"
    for qrels_file in qrels_dir.glob("*.tsv"):
        with open(qrels_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('query-id') or line.startswith('query_id'):
                    continue  # 跳过 header 或空行
                parts = line.split('\t')
                if len(parts) >= 3:
                    query_id, doc_id, relevance = parts[0], parts[1], int(parts[2])
                    if relevance > 0:
                        if query_id not in qrels:
                            qrels[query_id] = []
                        qrels[query_id].append(doc_id)

    return queries, qrels


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """计算 Recall@K。"""
    if not relevant:
        return 0.0
    retrieved_k = set(retrieved[:k])
    relevant_set = set(relevant)
    return len(retrieved_k & relevant_set) / len(relevant_set)


def mrr_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """计算 MRR@K。"""
    relevant_set = set(relevant)
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def run_eval(limit: int = 100, top_k: int = 10):
    """运行评估。"""
    print("初始化组件...")

    # 初始化 embedder
    print("  初始化 Doubao Embedder...")
    embedder = DoubaoEmbedder(
        api_key=DOUBAO_API_KEY,
        base_url=DOUBAO_BASE_URL,
        model=DOUBAO_MODEL,
    )

    # 初始化 Milvus
    print("  初始化 Milvus...")
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name="dureader_small",  # 与灌入脚本一致
        dim=2048,
    )

    # 初始化 BM25
    print("  初始化 BM25...")
    bm25 = InMemoryBM25Store()

    # 加载测试数据
    print("加载测试数据...")
    queries, qrels = load_dureader_test_data()
    print(f"  总查询数: {len(queries)}")
    print(f"  有标注的查询数: {len(qrels)}")

    # 只测试有标注且相关文档在已灌入范围内的查询
    # 读取已灌入的 doc_ids
    meta_store = SQLiteMetaStore("meta.db")
    all_docs = meta_store.list_docs()
    ingested_doc_ids = set(d["doc_id"] for d in all_docs["docs"])
    print(f"  已灌入文档数: {len(ingested_doc_ids)}")

    # 筛选有效的测试查询
    valid_queries = []
    for query_id, doc_ids in qrels.items():
        # 检查相关文档是否在已灌入的文档中
        if any(doc_id in ingested_doc_ids for doc_id in doc_ids):
            valid_queries.append(query_id)

    print(f"  有效测试查询数: {len(valid_queries)}")

    if limit > 0:
        valid_queries = valid_queries[:limit]
        print(f"  限制测试: {len(valid_queries)} 条")

    # 运行评估
    print(f"\n开始评估 (top_k={top_k})...")
    results = []
    start_time = time.time()

    for i, query_id in enumerate(valid_queries):
        query_text = queries.get(query_id, "")
        relevant_docs = qrels.get(query_id, [])

        # 检索
        query = Query(
            query=query_text,
            tenant_id="dureader",
            top_k=top_k,
        )

        # 向量检索
        query_vec = embedder.embed([query_text])[0]
        vector_results = milvus.search(query_vec, top_k=top_k, filters={"tenant_id": "dureader"})

        # 提取 doc_ids
        retrieved_doc_ids = [r[0].doc_id for r in vector_results]

        # 计算指标
        recall = recall_at_k(retrieved_doc_ids, relevant_docs, top_k)
        mrr = mrr_at_k(retrieved_doc_ids, relevant_docs, top_k)

        results.append({
            "query_id": query_id,
            "query": query_text[:50],
            "recall": recall,
            "mrr": mrr,
            "retrieved": len(retrieved_doc_ids),
            "relevant": len(relevant_docs),
        })

        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            avg_recall = sum(r["recall"] for r in results) / len(results)
            print(f"  [{i+1}/{len(valid_queries)}] Recall@{top_k}: {avg_recall:.3f}, 速率: {rate:.1f} q/s")

    # 汇总结果
    elapsed = time.time() - start_time
    avg_recall = sum(r["recall"] for r in results) / len(results) if results else 0
    avg_mrr = sum(r["mrr"] for r in results) / len(results) if results else 0

    print(f"\n{'='*50}")
    print(f"评估结果:")
    print(f"  测试查询数: {len(results)}")
    print(f"  Recall@{top_k}: {avg_recall:.4f}")
    print(f"  MRR@{top_k}: {avg_mrr:.4f}")
    print(f"  耗时: {elapsed:.1f}s")
    print(f"  速率: {len(results)/elapsed:.1f} q/s")
    print(f"{'='*50}")

    return {
        "num_queries": len(results),
        f"recall_at_{top_k}": avg_recall,
        f"mrr_at_{top_k}": avg_mrr,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="运行 DuReader 检索评估")
    parser.add_argument("--limit", type=int, default=100, help="测试查询数量限制")
    parser.add_argument("--top-k", type=int, default=10, help="检索 top_k")
    args = parser.parse_args()

    run_eval(limit=args.limit, top_k=args.top_k)
