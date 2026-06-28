"""续传 DuReader 数据到 Milvus (BGE-M3 embedding)。

从已入库的文档继续，补齐到目标数量。
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from pymilvus import MilvusClient
from standard_rag.embedders.local.bge_m3 import BgeM3Embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore
from standard_rag.stores.meta.sqlite import SQLiteMetaStore
from standard_rag.core.types import Chunk, Document


def resume_ingest(
    target_count: int = 5000,
    collection_name: str = "dureader_small",
    batch_size: int = 50,
    milvus_uri: str = "dureader_milvus.db",  # Milvus Lite 本地文件
    meta_db_path: str = "meta.db",  # SQLite 元数据数据库
) -> dict:
    """续传 DuReader 数据。

    Args:
        target_count: 目标文档总数
        collection_name: Milvus 集合名
        batch_size: 每批处理数量
        milvus_uri: Milvus Lite 数据库文件路径
        meta_db_path: SQLite 元数据数据库路径

    Returns:
        续传统计信息
    """
    # 强制离线模式使用本地缓存
    os.environ["HF_HUB_OFFLINE"] = "1"

    # 获取已入库的 doc_ids
    conn = sqlite3.connect(meta_db_path)
    cur = conn.cursor()
    try:
        cur.execute("SELECT doc_id FROM docs")
        ingested_ids = set(row[0] for row in cur.fetchall())
    except sqlite3.OperationalError:
        # 表不存在，说明是新数据库
        ingested_ids = set()
    conn.close()
    already_count = len(ingested_ids)
    print(f"已入库: {already_count} 文档")

    if already_count >= target_count:
        print("已达到目标，无需续传")
        return {"total": already_count, "new": 0}

    # 加载 corpus
    corpus_file = Path("data/dureader_corpus.json")
    with open(corpus_file, "r", encoding="utf-8") as f:
        corpus_data = json.load(f)

    # corpus 是 dict: doc_id -> text
    if isinstance(corpus_data, dict):
        corpus_items = list(corpus_data.items())[:target_count]
    else:
        # corpus 是 list
        corpus_items = [(d.get("_id") or d.get("id"), d.get("text") or d.get("content", ""))
                        for d in corpus_data[:target_count]]

    print(f"corpus 前 {target_count} 文档，待续传: {target_count - already_count}")

    # 初始化 BGE-M3
    print("加载 BGE-M3 embedder...")
    embedder = BgeM3Embedder(model="BAAI/bge-m3", device="cpu")
    dim = embedder.dim()
    print(f"  维度: {dim}")

    # 初始化 Milvus Lite（本地文件数据库）
    print(f"连接 Milvus Lite (uri={milvus_uri}, collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri=milvus_uri,
        collection_name=collection_name,
        dim=dim,
    )

    # 初始化 SQLite 元数据
    meta_store = SQLiteMetaStore(meta_db_path)

    # 筛选待续传文档
    to_ingest = [(doc_id, text) for doc_id, text in corpus_items
                 if doc_id not in ingested_ids]
    print(f"待续传: {len(to_ingest)} 文档")

    if not to_ingest:
        print("无待续传文档")
        return {"total": already_count, "new": 0}

    # 批量续传
    start_time = time.time()
    batch_texts = []
    batch_chunks = []
    batch_docs = []
    new_count = 0

    for i, (doc_id, text) in enumerate(to_ingest):
        if not text:
            continue

        chunk = Chunk(
            chunk_id=f"{doc_id}_0",
            doc_id=doc_id,
            tenant_id="dureader",
            content=text,
            meta={"source": f"dureader://{doc_id}"},
        )
        batch_chunks.append(chunk)
        batch_texts.append(text)
        batch_docs.append(Document(
            doc_id=doc_id,
            source=f"dureader://{doc_id}",
            mime="text/plain",
            content=text,
            tenant_id="dureader",
        ))

        # 达到批次大小时处理
        if len(batch_chunks) >= batch_size:
            vectors = embedder.embed(batch_texts)
            milvus.upsert(batch_chunks, vectors)

            # 写入元数据
            for doc in batch_docs:
                meta_store.upsert_doc(doc)
            meta_store.upsert_chunks(batch_chunks)

            new_count += len(batch_chunks)
            elapsed = time.time() - start_time
            rate = new_count / elapsed if elapsed > 0 else 0
            eta = (len(to_ingest) - new_count) / rate / 60 if rate > 0 else 0
            print(f"[{already_count + new_count}/{target_count}] "
                  f"速率: {rate:.1f} 篇/秒, 预计剩余: {eta:.1f} 分钟")

            batch_texts = []
            batch_chunks = []
            batch_docs = []

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        for doc in batch_docs:
            meta_store.upsert_doc(doc)
        meta_store.upsert_chunks(batch_chunks)
        new_count += len(batch_chunks)

    elapsed = time.time() - start_time
    print(f"\n完成! 续传 {new_count} 文档, 总耗时 {elapsed/60:.1f} 分钟")
    print(f"总入库: {already_count + new_count} 文档")

    return {
        "total": already_count + new_count,
        "new": new_count,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="续传 DuReader 数据")
    parser.add_argument("--count", type=int, default=5000, help="目标文档数")
    parser.add_argument("--collection", type=str, default="dureader_small", help="集合名")
    parser.add_argument("--batch", type=int, default=50, help="批量大小")
    parser.add_argument("--uri", type=str, default="dureader_milvus.db", help="Milvus Lite 数据库文件路径")
    parser.add_argument("--meta-db", type=str, default="meta.db", help="SQLite 元数据数据库路径")
    args = parser.parse_args()

    result = resume_ingest(
        target_count=args.count,
        collection_name=args.collection,
        batch_size=args.batch,
        milvus_uri=args.uri,
        meta_db_path=args.meta_db,
    )
    print(f"\n结果: {result}")