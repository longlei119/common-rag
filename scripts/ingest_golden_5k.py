#!/usr/bin/env python
"""导入 DuReader 5K 测试数据到新 Milvus 集合。

用法：
    python scripts/ingest_golden_5k.py --test 10    # 先测试 10 条
    python scripts/ingest_golden_5k.py              # 导入全部 5000 条
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.core.types import Chunk
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore


def ingest_golden_5k(
    limit: int = 5000,
    collection_name: str = "dureader_5k",
    tenant_id: str = "dureader_5k",
    batch_size: int = 50,
) -> dict:
    """导入 DuReader 5K 测试数据到 Milvus。

    Args:
        limit: 导入文档数量（默认 5000，可先用 10 测试）
        collection_name: Milvus collection 名称
        tenant_id: 租户 ID
        batch_size: 批量处理大小

    Returns:
        导入统计信息
    """
    # 加载数据
    data_file = Path("data/dureader_small.json")
    if not data_file.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_file}")

    print(f"加载数据: {data_file}")
    with open(data_file, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    print(f"共 {len(corpus)} 条文档")

    # 初始化 embedder
    s = Settings()
    s.embedder.provider = "bge_small_zh"
    s.embedder.model = "models/bge-small-zh-v1.5"
    s.embedder.dim = 512
    s.embedder.device = "cpu"

    print("加载 BGE-small-zh embedder...")
    embedder = build_embedder(s)

    # 连接 Milvus
    print(f"连接 Milvus (collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name=collection_name,
        dim=s.embedder.dim,
    )

    # 批量导入
    start_time = time.time()
    batch_texts: list[str] = []
    batch_chunks: list[Chunk] = []
    total_ingested = 0
    docs_to_ingest = corpus[:limit]

    print(f"\n准备导入 {len(docs_to_ingest)} 条文档到集合 '{collection_name}'...")
    print(f"Tenant ID: {tenant_id}")
    print("-" * 60)

    for doc in docs_to_ingest:
        doc_id = doc.get("_id")
        text = doc.get("text") or doc.get("contents") or doc.get("content", "")

        if doc_id and text:
            # 截断超长文本（Milvus VARCHAR max_length 是字节，不是字符）
            text_bytes = text.encode('utf-8')
            if len(text_bytes) > 65000:  # 留一些安全余量
                # 简单截断到 65000 字节
                text_truncated = text_bytes[:65000].decode('utf-8', errors='ignore')
            else:
                text_truncated = text

            chunk = Chunk(
                chunk_id=f"{doc_id}_0",
                doc_id=doc_id,
                tenant_id=tenant_id,
                content=text_truncated,
                meta={"source": "dureader_small.json", "benchmark": "dureader_5k"},
            )
            batch_chunks.append(chunk)
            batch_texts.append(text_truncated)

        if len(batch_chunks) >= batch_size:
            vectors = embedder.embed(batch_texts)
            milvus.upsert(batch_chunks, vectors)
            total_ingested += len(batch_chunks)

            elapsed = time.time() - start_time
            rate = total_ingested / elapsed if elapsed > 0 else 0
            print(f"[{total_ingested}/{len(docs_to_ingest)}] "
                  f"速率: {rate:.2f} 条/秒")

            batch_texts = []
            batch_chunks = []

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        total_ingested += len(batch_chunks)

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"完成！共导入 {total_ingested} 条文档")
    print(f"耗时: {elapsed:.2f} 秒")
    print(f"平均速率: {total_ingested/elapsed:.2f} 条/秒")
    print(f"集合: {collection_name}")
    print(f"租户: {tenant_id}")

    return {
        "total": total_ingested,
        "collection": collection_name,
        "tenant_id": tenant_id,
        "elapsed_seconds": round(elapsed, 2),
        "rate_per_second": round(total_ingested / elapsed, 2),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="导入 DuReader 5K 测试数据到 Milvus")
    parser.add_argument("--test", type=int, help="测试导入 N 条")
    parser.add_argument("--collection", type=str, default="dureader_5k", help="Collection 名称")
    parser.add_argument("--tenant", type=str, default="dureader_5k", help="Tenant ID")
    parser.add_argument("--batch", type=int, default=50, help="批量处理大小")

    args = parser.parse_args()

    limit = args.test if args.test else 5000

    result = ingest_golden_5k(
        limit=limit,
        collection_name=args.collection,
        tenant_id=args.tenant,
        batch_size=args.batch,
    )
    print(f"\n导入结果: {json.dumps(result, indent=2, ensure_ascii=False)}")
