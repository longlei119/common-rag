"""灌入 DuReader 测试数据，验证文档和 chunk 关联。

用法:
    python scripts/ingest_dureader_test.py --limit 100

会灌入 100 篇文档到 Milvus + SQLite，然后通过 API 验证：
1. /docs 返回文档列表
2. /docs/{doc_id} 返回文档详情 + chunks
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.core.types import Document
from standard_rag.embedders import build_embedder
from standard_rag.stores.meta.sqlite import SQLiteMetaStore
from standard_rag.stores.vector.milvus import MilvusVectorStore


def ingest_dureader(
    corpus_file: str,
    limit: int = 100,
    batch_size: int = 10,
    collection_name: str = "dureader_test",
) -> dict:
    """灌入 DuReader 数据到 Milvus + SQLite。

    Args:
        corpus_file: corpus.json 文件路径
        limit: 灌入文档数量限制
        batch_size: 批量 embedding 大小
        collection_name: Milvus collection 名称

    Returns:
        灌入结果统计
    """
    # 初始化配置
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024
    s.embedder.device = "cpu"
    s.embedder.model = "C:/tmp/bge-m3-local"

    # 初始化组件
    print("初始化 embedder...")
    embedder = build_embedder(s)

    print(f"初始化 Milvus (collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name=collection_name,
        dim=s.embedder.dim,
    )

    # SQLite 元数据存储（使用与服务一致的路径）
    db_path = Path("uploads/../meta.db")  # 与 RAGClient 默认路径一致
    db_path.parent.mkdir(parents=True, exist_ok=True)
    meta_store = SQLiteMetaStore(str(db_path.resolve()))

    # 读取 corpus
    print(f"读取 {corpus_file}...")
    with open(corpus_file, 'r', encoding='utf-8') as f:
        docs = json.load(f)

    if limit > 0:
        docs = docs[:limit]

    print(f"准备灌入 {len(docs)} 篇文档")

    # 批量灌入
    start_time = time.time()
    ingested = 0
    batch_docs = []
    batch_texts = []

    for i, doc in enumerate(docs):
        doc_id = doc.get("_id") or doc.get("id")
        text = doc.get("text", "")
        # 使用 title 字段，如果没有则用 text 前 50 字作为标题
        title = doc.get("title", "") or text[:50].strip() + "..."

        if not doc_id or not text:
            continue

        # 截断超长文本
        text = text[:512]

        # 创建 Document 和 Chunk
        document = Document(
            doc_id=doc_id,
            source=f"dureader://{doc_id}",
            mime="text/plain",
            content=text,
            tenant_id="dureader",
            meta={
                "source": f"dureader://{doc_id}",
                "title": title,
                "doc_name": title,  # 用于 UI 显示
            },
        )

        batch_docs.append(document)
        batch_texts.append(text)

        if len(batch_docs) >= batch_size:
            # 批量 embedding
            vectors = embedder.embed(batch_texts)

            # 写入 Milvus 和 SQLite
            for d, v in zip(batch_docs, vectors):
                from standard_rag.core.types import Chunk
                chunk = Chunk(
                    chunk_id=f"{d.doc_id}_0",
                    doc_id=d.doc_id,
                    tenant_id=d.tenant_id,
                    content=d.content,
                    meta=d.meta,
                )
                milvus.upsert([chunk], [v])
                meta_store.upsert_doc(d)
                meta_store.upsert_chunks([chunk])
                ingested += 1

            batch_docs = []
            batch_texts = []

            # 进度
            elapsed = time.time() - start_time
            rate = ingested / elapsed if elapsed > 0 else 0
            print(f"[{ingested}/{len(docs)}] 已灌入, 速率: {rate:.1f} 篇/秒")

    # 处理剩余
    if batch_docs:
        vectors = embedder.embed(batch_texts)
        for d, v in zip(batch_docs, vectors):
            from standard_rag.core.types import Chunk
            chunk = Chunk(
                chunk_id=f"{d.doc_id}_0",
                doc_id=d.doc_id,
                tenant_id=d.tenant_id,
                content=d.content,
                meta=d.meta,
            )
            milvus.upsert([chunk], [v])
            meta_store.upsert_doc(d)
            meta_store.upsert_chunks([chunk])
            ingested += 1

    elapsed = time.time() - start_time

    # 验证
    print("\n验证结果:")
    all_docs = meta_store.list_docs("dureader")
    print(f"  SQLite 文档数: {len(all_docs)}")

    if all_docs:
        first_doc = all_docs[0]
        chunks = meta_store.list_chunks(first_doc["doc_id"])
        print(f"  第一篇文档: {first_doc['doc_id']}")
        print(f"  该文档 chunks 数: {len(chunks)}")
        if chunks:
            print(f"  第一个 chunk 内容预览: {chunks[0]['content'][:50]}...")

    return {
        "total_docs": len(docs),
        "ingested": ingested,
        "elapsed_seconds": elapsed,
        "rate": ingested / elapsed if elapsed > 0 else 0,
        "sqlite_docs": len(all_docs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="灌入 DuReader 测试数据")
    parser.add_argument(
        "--corpus",
        default="data/dureader_corpus.json",
        help="corpus.json 文件路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="灌入文档数量限制（0 表示全部）",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=10,
        help="批量 embedding 大小",
    )
    parser.add_argument(
        "--collection",
        default="dureader_test",
        help="Milvus collection 名称",
    )

    args = parser.parse_args()

    result = ingest_dureader(
        corpus_file=args.corpus,
        limit=args.limit,
        batch_size=args.batch,
        collection_name=args.collection,
    )

    print(f"\n完成！")
    print(f"  灌入: {result['ingested']} 篇")
    print(f"  耗时: {result['elapsed_seconds']:.1f} 秒")
    print(f"  速率: {result['rate']:.1f} 篇/秒")
    print(f"  SQLite 文档数: {result['sqlite_docs']}")
