"""DuReader 数据灌入脚本。

灌入指定数量的 DuReader corpus 文档到 Milvus。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from pymilvus import MilvusClient

from standard_rag.config import Settings
from standard_rag.core.types import Document
from standard_rag.sdk import RAGClient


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


def ingest_dureader(
    target_count: int = 20000,
    collection_prefix: str = "dureader_full_",
    batch_size: int = 100,
) -> dict:
    """灌入 DuReader 数据。

    Args:
        target_count: 目标灌入数量
        collection_prefix: Milvus collection 前缀
        batch_size: 每批处理数量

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

    # 配置 RAGClient
    s = Settings()
    s.vector_store.provider = "milvus"
    s.vector_store.uri = "localhost:19530"
    s.vector_store.collection_prefix = collection_prefix
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024
    s.embedder.device = os.environ.get("STDRAG_BGE_M3_DEVICE", "cpu")
    model_path = os.environ.get("BGE_M3_MODEL_PATH")
    if model_path:
        s.embedder.model = model_path
    s.keyword_store.provider = "bm25"

    print(f"初始化 RAGClient (collection_prefix={collection_prefix})...")
    rag = RAGClient(s)

    # 读取 corpus 并灌入
    start_time = time.time()
    batch_docs = []
    new_ingested = 0
    current_idx = 0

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

                # 逐篇灌入
                if doc_id and text:
                    try:
                        rag.ingest_pipeline.ingest_document(Document(
                            doc_id=doc_id,
                            source=f"dureader://{doc_id}",
                            mime="text/plain",
                            content=text,
                            tenant_id="dureader",
                        ))
                        new_ingested += 1
                    except Exception as e:
                        print(f"警告：灌入 {doc_id} 失败: {e}")
                        continue

                    total_so_far = already_ingested + new_ingested

                    # 每 batch_size 篇保存进度并打印状态
                    if new_ingested % batch_size == 0:
                        progress["last_doc_idx"] = current_idx
                        progress["total_ingested"] = total_so_far
                        save_progress(collection_prefix, progress)

                        elapsed = time.time() - start_time
                        rate = new_ingested / elapsed if elapsed > 0 else 0
                        eta = (target_count - total_so_far) / rate if rate > 0 else 0

                        print(f"[{total_so_far}/{target_count}] 已灌入 {new_ingested} 篇，"
                              f"速率: {rate:.1f} 篇/秒，预计剩余: {eta/60:.1f} 分钟")

            except json.JSONDecodeError:
                print(f"警告：跳过无效 JSON 行 {current_idx}")

            current_idx += 1

    # 处理剩余（进度已在循环中实时保存）
    elapsed = time.time() - start_time
    progress["last_doc_idx"] = current_idx
    progress["total_ingested"] = already_ingested + new_ingested
    save_progress(collection_prefix, progress)

    # 最终进度保存
    progress["last_doc_idx"] = current_idx
    progress["total_ingested"] = already_ingested + new_ingested
    save_progress(collection_prefix, progress)

    elapsed = time.time() - start_time
    print(f"\n完成！共灌入 {new_ingested} 篇，总耗时 {elapsed/60:.1f} 分钟")

    return {
        "total": already_ingested + new_ingested,
        "new": new_ingested,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="灌入 DuReader 数据到 Milvus")
    parser.add_argument("--count", type=int, default=20000, help="目标灌入数量")
    parser.add_argument("--prefix", type=str, default="dureader_full_", help="Collection 前缀")
    parser.add_argument("--batch", type=int, default=100, help="批量大小")

    args = parser.parse_args()

    result = ingest_dureader(
        target_count=args.count,
        collection_prefix=args.prefix,
        batch_size=args.batch,
    )
    print(f"\n结果: {result}")