"""快速测试检索速度。

用法：
    python scripts/test_retrieval_speed.py --queries 100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore


def test_speed(num_queries: int = 100, collection: str = "dureader_512_test", dim: int = 512):
    """测试检索速度。"""
    # 加载 queries
    cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"
    queries_file = cache_dir / "queries.jsonl"

    queries = []
    with open(queries_file, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            queries.append((item["_id"], item["text"]))
            if len(queries) >= num_queries:
                break

    print(f"加载 {len(queries)} 个查询")

    # 初始化 embedder
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = dim
    s.embedder.device = "cpu"
    model_path = Path("C:/tmp/bge-m3-local")
    if model_path.exists():
        s.embedder.model = str(model_path)

    print(f"加载 embedder (dim={dim})...")
    embedder = build_embedder(s)

    # 连接 Milvus
    print(f"连接 Milvus (collection={collection})...")
    milvus = MilvusVectorStore(uri="localhost:19530", collection_name=collection, dim=dim)

    # 预热
    qvec = embedder.embed([queries[0][1]])[0]
    milvus.search(qvec, top_k=10, tenant_id="dureader_512_test")
    print("预热完成")

    # 测试
    print(f"\n开始 {num_queries} 个查询测试...")
    latencies = []
    start = time.time()

    for i, (qid, qtext) in enumerate(queries):
        t0 = time.time()
        qvec = embedder.embed([qtext])[0]
        milvus.search(qvec, top_k=10, tenant_id="dureader_512_test")
        latencies.append(time.time() - t0)

        if (i + 1) % 20 == 0:
            avg = sum(latencies[-20:]) / 20 * 1000
            print(f"[{i+1}/{num_queries}] 平均 {avg:.1f}ms")

    total = time.time() - start
    avg_ms = sum(latencies) / len(latencies) * 1000
    qps = num_queries / total

    print(f"\n完成！总耗时 {total:.1f}s, QPS={qps:.1f}, 平均延迟={avg_ms:.1f}ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--collection", type=str, default="dureader_512_test")
    parser.add_argument("--dim", type=int, default=512)
    args = parser.parse_args()

    test_speed(args.queries, args.collection, args.dim)