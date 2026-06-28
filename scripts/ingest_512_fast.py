"""快速导入 512 维度数据到新 collection。

用法：
    python scripts/ingest_512_fast.py --docs 5000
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


def ingest_512(num_docs: int = 5000, collection: str = "dureader_512_test"):
    """导入数据。"""
    # 加载 corpus
    cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"
    corpus_file = cache_dir / "corpus.jsonl"

    docs = []
    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            docs.append(doc)
            if len(docs) >= num_docs:
                break

    print(f"加载 {len(docs)} 篇文档")

    # 初始化
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 512
    s.embedder.device = "cpu"
    model_path = Path("C:/tmp/bge-m3-local")
    if model_path.exists():
        s.embedder.model = str(model_path)

    print("加载 embedder...")
    embedder = build_embedder(s)

    milvus = MilvusVectorStore(uri="localhost:19530", collection_name=collection, dim=512)
    print(f"连接 Milvus: {collection}")

    # 批量导入
    batch_size = 100
    start = time.time()
    total = 0

    for i in range(0, len(docs), batch_size):
        batch_docs = docs[i:i+batch_size]
        texts = [d.get("text") or d.get("contents") or "" for d in batch_docs]
        chunks = [
            Chunk(
                chunk_id=f"{d['_id']}_0",
                doc_id=d["_id"],
                tenant_id="dureader_512_test",
                content=t,
                meta={"source": f"dureader_512://{d['_id']}"},
            )
            for d, t in zip(batch_docs, texts)
        ]

        vectors = embedder.embed(texts)
        milvus.upsert(chunks, vectors)
        total += len(chunks)

        if total % 500 == 0:
            elapsed = time.time() - start
            print(f"[{total}/{num_docs}] {elapsed:.1f}s, {total/elapsed:.0f} docs/s")

    elapsed = time.time() - start
    print(f"\n完成: {total} 篇, {elapsed:.1f}s, {total/elapsed:.0f} docs/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=5000)
    parser.add_argument("--collection", type=str, default="dureader_512_test")
    args = parser.parse_args()
    ingest_512(args.docs, args.collection)