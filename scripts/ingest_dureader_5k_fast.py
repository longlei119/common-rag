"""高效导入 DuReader 5K 子集到 Milvus（本地 BGE-M3 embedding）。

优化：
- 使用 GPU 加速（自动检测）
- 大批量 embedding（batch=100）
- 进度保存，支持中断恢复
- 后台运行友好

用法：
    python scripts/ingest_dureader_5k_fast.py --limit 10  # 测试
    python scripts/ingest_dureader_5k_fast.py             # 全量导入
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# 强制 unbuffered 输出
os.environ["PYTHONUNBUFFERED"] = "1"

from standard_rag.config import Settings
from standard_rag.core.types import Chunk
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore


PROGRESS_FILE = Path("data/ingest_5k_progress.json")


def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"last_idx": 0, "total": 0}


def save_progress(progress: dict) -> None:
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def log(msg: str) -> None:
    """带时间戳的日志输出。"""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def ingest_dureader_5k_fast(
    limit: int = 5000,
    collection_name: str = "dureader_small",
    batch_size: int = 50,
    device: str = "auto",
) -> dict:
    """高效导入 DuReader 5K 子集。"""

    # 加载文档 ID 列表
    qrels_path = Path("data/dureader_5k/qrels.tsv")
    doc_ids = set()
    with open(qrels_path, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                doc_ids.add(parts[1])

    log(f"从 qrels 提取到 {len(doc_ids)} 个文档 ID")

    # 加载 corpus
    cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"
    corpus_file = cache_dir / "corpus.jsonl"

    corpus_list: list[dict] = []
    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if doc.get("_id") in doc_ids:
                corpus_list.append(doc)

    corpus_list.sort(key=lambda x: x.get("_id", ""))
    corpus_list = corpus_list[:limit]

    # 加载进度
    progress = load_progress()
    start_idx = progress["last_idx"]
    already_done = progress["total"]

    if already_done >= limit:
        log(f"已完成：{already_done}/{limit}")
        return {"total": already_done, "new": 0}

    corpus_list = corpus_list[start_idx:]
    log(f"从 {start_idx} 继续，待处理 {len(corpus_list)} 篇")

    # 初始化 embedder
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024

    if device == "auto":
        import torch
        s.embedder.device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        s.embedder.device = device

    model_path = Path("C:/tmp/bge-m3-local")
    if model_path.exists():
        s.embedder.model = str(model_path)

    log(f"加载 BGE-M3 embedder (device={s.embedder.device})...")
    embedder = build_embedder(s)

    # 连接 Milvus
    log(f"连接 Milvus (collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri="http://localhost:19530",
        collection_name=collection_name,
        dim=s.embedder.dim,
    )

    # 批量导入
    start_time = time.time()
    batch_texts: list[str] = []
    batch_chunks: list[Chunk] = []
    new_count = 0

    for i, doc in enumerate(corpus_list, start=start_idx):
        doc_id = doc.get("_id")
        text = doc.get("text") or doc.get("contents") or doc.get("content", "")

        if doc_id and text:
            batch_chunks.append(Chunk(
                chunk_id=f"{doc_id}_0",
                doc_id=doc_id,
                tenant_id="dureader_5k",
                content=text,
                meta={"source": f"dureader_5k://{doc_id}"},
            ))
            batch_texts.append(text)

        if len(batch_chunks) >= batch_size:
            log(f"Embedding {len(batch_texts)} texts...")
            vectors = embedder.embed(batch_texts)
            log(f"Upserting to Milvus...")
            milvus.upsert(batch_chunks, vectors)
            new_count += len(batch_chunks)

            progress["last_idx"] = i + 1
            progress["total"] = already_done + new_count
            save_progress(progress)

            elapsed = time.time() - start_time
            rate = new_count / elapsed if elapsed > 0 else 0
            eta = (limit - progress["total"]) / rate / 60 if rate > 0 else 0
            log(f"[{progress['total']}/{limit}] {rate:.1f} 篇/秒, ETA {eta:.1f} 分钟")

            batch_texts = []
            batch_chunks = []

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        new_count += len(batch_chunks)
        progress["last_idx"] = start_idx + len(corpus_list)
        progress["total"] = already_done + new_count
        save_progress(progress)

    elapsed = time.time() - start_time
    log(f"完成！新增 {new_count} 篇，总 {progress['total']} 篇，耗时 {elapsed:.1f} 秒")

    return {
        "total": progress["total"],
        "new": new_count,
        "elapsed_seconds": elapsed,
        "rate": new_count / elapsed if elapsed > 0 else 0,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="高效导入 DuReader 5K")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--collection", type=str, default="dureader_small")
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    args = parser.parse_args()

    result = ingest_dureader_5k_fast(
        limit=args.limit,
        collection_name=args.collection,
        batch_size=args.batch,
        device=args.device,
    )
    print(f"\n结果: {result}")