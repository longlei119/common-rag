"""DuReader 高效批量灌入脚本。

使用批量 embedding + 批量 Milvus upsert，比逐篇灌入快 10-50 倍。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from pymilvus import MilvusClient

from standard_rag.config import Settings
from standard_rag.core.types import Chunk
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore
from standard_rag.stores.keyword.bm25 import InMemoryBM25Store


def get_progress_file(collection_prefix: str) -> Path:
    """获取进度文件路径。"""
    cache_dir = Path.home() / ".cache" / "standard-rag" / "ingest_progress"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{collection_prefix}progress.json"


def load_progress(collection_prefix: str) -> dict:
    """加载已保存的进度。"""
    progress_file = get_progress_file(collection_prefix)
    if progress_file.exists():
        with open(progress_file, encoding="utf-8") as f:
            return json.load(f)
    return {"last_doc_idx": 0, "total_ingested": 0}


def save_progress(collection_prefix: str, progress: dict) -> None:
    """保存进度。"""
    progress_file = get_progress_file(collection_prefix)
    with open(progress_file, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def ingest_dureader_fast(
    target_count: int = 100001,
    collection_prefix: str = "dureader_full_",
    batch_size: int = 500,
    embed_batch_size: int = 32,
) -> dict:
    """高效批量灌入 DuReader 数据。

    Args:
        target_count: 目标灌入数量
        collection_prefix: Milvus collection 前缀
        batch_size: 每批 Milvus upsert 数量（chunks）
        embed_batch_size: embedding 模型内部批次大小

    Returns:
        灌入统计信息
    """
    # 加载进度
    progress = load_progress(collection_prefix)
    start_idx = progress["last_doc_idx"]
    already_ingested = progress["total_ingested"]

    print(f"进度：已灌入 {already_ingested} 篇，从第 {start_idx + 1} 篇继续")
    print(f"目标：灌入 {target_count} 篇")

    if already_ingested >= target_count:
        print("已达到目标数量，无需继续灌入")
        return {"total": already_ingested, "new": 0}

    # 加载 DuReader corpus
    cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"
    corpus_file = cache_dir / "corpus.jsonl"

    if not corpus_file.exists():
        raise FileNotFoundError(f"corpus.jsonl 不存在: {corpus_file}")

    # 初始化组件（不通过 RAGClient，直接用底层组件）
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024
    s.embedder.device = os.environ.get("STDRAG_BGE_M3_DEVICE", "cpu")
    model_path = os.environ.get("BGE_M3_MODEL_PATH")
    if model_path:
        s.embedder.model = model_path

    print("加载 BGE-M3 embedder...")
    embedder = build_embedder(s)

    # 直接初始化 Milvus
    collection_name = f"{collection_prefix}default"
    print(f"连接 Milvus (collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name=collection_name,
        dim=s.embedder.dim,
    )

    # BM25 关键词索引（可选，内存）
    bm25 = InMemoryBM25Store()

    # 读取 corpus 并批量灌入
    start_time = time.time()
    batch_texts: list[str] = []
    batch_chunks: list[Chunk] = []
    new_ingested = 0
    current_idx = 0
    docs_processed = 0

    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            if current_idx < start_idx:
                current_idx += 1
                continue

            if current_idx >= target_count:
                break

            try:
                doc = json.loads(line)
                doc_id = doc.get("_id") or doc.get("id")
                text = doc.get("text") or doc.get("contents") or doc.get("content", "")

                if doc_id and text:
                    # 每个文档创建一个 chunk（不做分块，DuReader 文档较短）
                    chunk = Chunk(
                        chunk_id=f"{doc_id}_0",
                        doc_id=doc_id,
                        tenant_id="dureader",
                        content=text,
                        meta={"source": f"dureader://{doc_id}"},
                    )
                    batch_chunks.append(chunk)
                    batch_texts.append(text)
                    docs_processed += 1

                # 批量灌入
                if len(batch_chunks) >= batch_size:
                    # 批量生成 embedding
                    vectors = embedder.embed(batch_texts)

                    # 批量写入 Milvus
                    milvus.upsert(batch_chunks, vectors)

                    # 批量写入 BM25
                    bm25.upsert(batch_chunks)

                    new_ingested += len(batch_chunks)
                    total_so_far = already_ingested + new_ingested

                    # 更新进度
                    progress["last_doc_idx"] = current_idx
                    progress["total_ingested"] = total_so_far
                    save_progress(collection_prefix, progress)

                    elapsed = time.time() - start_time
                    rate = docs_processed / elapsed if elapsed > 0 else 0
                    eta = (target_count - total_so_far) / rate if rate > 0 else 0

                    print(f"[{total_so_far}/{target_count}] 已处理 {docs_processed} 篇，"
                          f"速率: {rate:.1f} 篇/秒，预计剩余: {eta/60:.1f} 分钟")

                    batch_texts = []
                    batch_chunks = []

            except json.JSONDecodeError:
                print(f"警告：跳过无效 JSON 行 {current_idx}")

            current_idx += 1

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        bm25.upsert(batch_chunks)
        new_ingested += len(batch_chunks)

    # 最终进度保存
    progress["last_doc_idx"] = current_idx
    progress["total_ingested"] = already_ingested + new_ingested
    save_progress(collection_prefix, progress)

    elapsed = time.time() - start_time
    print(f"\n完成！共处理 {docs_processed} 篇文档，生成 {new_ingested} chunks，总耗时 {elapsed/60:.1f} 分钟")

    return {
        "total": already_ingested + new_ingested,
        "new": new_ingested,
        "docs_processed": docs_processed,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="高效批量灌入 DuReader 数据到 Milvus")
    parser.add_argument("--count", type=int, default=100001, help="目标灌入数量")
    parser.add_argument("--prefix", type=str, default="dureader_full_", help="Collection 前缀")
    parser.add_argument("--batch", type=int, default=500, help="Milvus upsert 批量大小")
    parser.add_argument("--embed-batch", type=int, default=32, help="Embedding 批量大小")

    args = parser.parse_args()

    result = ingest_dureader_fast(
        target_count=args.count,
        collection_prefix=args.prefix,
        batch_size=args.batch,
        embed_batch_size=args.embed_batch,
    )
    print(f"\n结果: {result}")