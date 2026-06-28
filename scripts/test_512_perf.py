"""测试 512 维度向量库性能。

用法：
    python scripts/test_512_perf.py --docs 5000 --queries 100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.core.types import Chunk
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore


def test_512_performance(
    num_docs: int = 5000,
    num_queries: int = 100,
    collection_name: str = "dureader_512_test",
) -> dict:
    """测试 512 维度向量库导入和检索性能。

    Args:
        num_docs: 导入文档数量
        num_queries: 测试查询数量
        collection_name: Milvus collection 名称

    Returns:
        性能统计
    """
    # 加载文档 ID
    qrels_path = Path("data/dureader_5k/qrels.tsv")
    doc_ids = set()
    query_ids = []

    with open(qrels_path, encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                doc_ids.add(parts[1])
                if len(query_ids) < num_queries:
                    query_ids.append(parts[0])

    print(f"从 qrels 提取到 {len(doc_ids)} 个文档 ID")
    print(f"准备测试 {num_queries} 个查询")

    # 加载 corpus
    cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"
    corpus_file = cache_dir / "corpus.jsonl"

    if not corpus_file.exists():
        raise FileNotFoundError(f"corpus.jsonl 不存在: {corpus_file}")

    # 建立 ID -> 文档映射
    corpus_map: dict[str, dict] = {}
    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_id = doc.get("_id")
            if doc_id in doc_ids:
                corpus_map[doc_id] = doc

    print(f"从 corpus 匹配到 {len(corpus_map)} 个文档")

    # 加载 queries
    queries_file = cache_dir / "queries.jsonl"
    queries_map: dict[str, str] = {}
    if queries_file.exists():
        with open(queries_file, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                qid = item.get("_id")
                if qid in query_ids:
                    queries_map[qid] = item.get("text", "")

    print(f"加载了 {len(queries_map)} 个查询文本")

    # 初始化 512 维 embedder
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 512  # 关键：512 维度
    s.embedder.device = "cpu"
    model_path = Path("C:/tmp/bge-m3-local")
    if model_path.exists():
        s.embedder.model = str(model_path)

    print(f"加载本地 BGE-M3 embedder (dim={s.embedder.dim})...")
    embedder = build_embedder(s)

    # 连接 Milvus（新 collection）
    print(f"连接 Milvus (collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name=collection_name,
        dim=s.embedder.dim,
    )

    results = {
        "dim": s.embedder.dim,
        "num_docs": 0,
        "num_queries": num_queries,
    }

    # ========== 导入测试 ==========
    print("\n" + "=" * 60)
    print("阶段 1: 文档导入测试")
    print("=" * 60)

    batch_size = 50
    start_time = time.time()
    batch_texts: list[str] = []
    batch_chunks: list[Chunk] = []
    total_ingested = 0
    docs_to_ingest = list(corpus_map.values())[:num_docs]

    print(f"准备导入 {len(docs_to_ingest)} 个文档...")

    for doc in docs_to_ingest:
        doc_id = doc.get("_id")
        text = doc.get("text") or doc.get("contents") or doc.get("content", "")

        if doc_id and text:
            chunk = Chunk(
                chunk_id=f"{doc_id}_0",
                doc_id=doc_id,
                tenant_id="dureader_512_test",
                content=text,
                meta={"source": f"dureader_512_test://{doc_id}"},
            )
            batch_chunks.append(chunk)
            batch_texts.append(text)

        if len(batch_chunks) >= batch_size:
            vectors = embedder.embed(batch_texts)
            milvus.upsert(batch_chunks, vectors)
            total_ingested += len(batch_chunks)

            elapsed = time.time() - start_time
            rate = total_ingested / elapsed if elapsed > 0 else 0
            print(f"[{total_ingested}/{len(docs_to_ingest)}] 速率: {rate:.2f} 篇/秒")

            batch_texts = []
            batch_chunks = []

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        total_ingested += len(batch_chunks)

    ingest_elapsed = time.time() - start_time
    print(f"\n导入完成！共 {total_ingested} 篇文档，耗时 {ingest_elapsed:.2f} 秒")
    print(f"平均速率: {total_ingested/ingest_elapsed:.2f} 篇/秒")

    results["num_docs"] = total_ingested
    results["ingest_elapsed_seconds"] = ingest_elapsed
    results["ingest_rate_per_second"] = total_ingested / ingest_elapsed

    # ========== 检索测试 ==========
    print("\n" + "=" * 60)
    print("阶段 2: 检索性能测试")
    print("=" * 60)

    test_queries = list(queries_map.items())[:num_queries]
    print(f"准备测试 {len(test_queries)} 个查询...")

    # 先预热
    if test_queries:
        qid, qtext = test_queries[0]
        qvec = embedder.embed([qtext])[0]
        milvus.search(qvec, top_k=10, tenant_id="dureader_512_test")
        print("预热完成")

    # 正式测试
    latencies = []
    start_time = time.time()

    for i, (qid, qtext) in enumerate(test_queries):
        t0 = time.time()
        qvec = embedder.embed([qtext])[0]
        results_list = milvus.search(qvec, top_k=10, tenant_id="dureader_512_test")
        latency = time.time() - t0
        latencies.append(latency)

        if (i + 1) % 10 == 0:
            avg_latency = sum(latencies[-10:]) / 10
            print(f"[{i+1}/{len(test_queries)}] 最近 10 查询平均延迟: {avg_latency*1000:.2f}ms")

    query_elapsed = time.time() - start_time
    avg_latency_ms = sum(latencies) / len(latencies) * 1000 if latencies else 0
    p50_latency_ms = sorted(latencies)[len(latencies)//2] * 1000 if latencies else 0
    p95_latency_ms = sorted(latencies)[int(len(latencies)*0.95)] * 1000 if latencies else 0
    p99_latency_ms = sorted(latencies)[int(len(latencies)*0.99)] * 1000 if latencies else 0
    qps = len(test_queries) / query_elapsed if query_elapsed > 0 else 0

    print(f"\n检索测试完成！")
    print(f"总查询数: {len(test_queries)}")
    print(f"总耗时: {query_elapsed:.2f} 秒")
    print(f"QPS: {qps:.2f} 查询/秒")
    print(f"平均延迟: {avg_latency_ms:.2f}ms")
    print(f"P50 延迟: {p50_latency_ms:.2f}ms")
    print(f"P95 延迟: {p95_latency_ms:.2f}ms")
    print(f"P99 延迟: {p99_latency_ms:.2f}ms")

    results["query_elapsed_seconds"] = query_elapsed
    results["qps"] = qps
    results["avg_latency_ms"] = avg_latency_ms
    results["p50_latency_ms"] = p50_latency_ms
    results["p95_latency_ms"] = p95_latency_ms
    results["p99_latency_ms"] = p99_latency_ms

    # ========== 总结 ==========
    print("\n" + "=" * 60)
    print("性能测试总结")
    print("=" * 60)
    print(f"向量维度: {results['dim']}")
    print(f"文档数量: {results['num_docs']}")
    print(f"导入耗时: {results['ingest_elapsed_seconds']:.2f}s ({results['ingest_rate_per_second']:.2f} 篇/秒)")
    print(f"查询数量: {results['num_queries']}")
    print(f"查询 QPS: {results['qps']:.2f}")
    print(f"平均延迟: {results['avg_latency_ms']:.2f}ms")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="测试 512 维度向量库性能")
    parser.add_argument("--docs", type=int, default=5000, help="导入文档数量")
    parser.add_argument("--queries", type=int, default=100, help="测试查询数量")
    parser.add_argument("--collection", type=str, default="dureader_512_test", help="Collection 名称")

    args = parser.parse_args()

    result = test_512_performance(
        num_docs=args.docs,
        num_queries=args.queries,
        collection_name=args.collection,
    )
    print(f"\n结果: {json.dumps(result, indent=2, ensure_ascii=False)}")
