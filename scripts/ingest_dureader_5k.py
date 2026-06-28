"""导入 DuReader 5K 子集到 Milvus（本地 BGE-M3 embedding）。

用法：
    python scripts/ingest_dureader_5k.py --limit 10   # 先测试 10 个
    python scripts/ingest_dureader_5k.py              # 导入全部 5000 个
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.core.types import Chunk
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore


def ingest_dureader_5k(
    limit: int = 5000,
    collection_name: str = "dureader_small",
    batch_size: int = 50,
) -> dict:
    """导入 DuReader 5K 子集到 Milvus。

    Args:
        limit: 导入文档数量（默认 5000，可先用 10 测试）
        collection_name: Milvus collection 名称
        batch_size: 批量处理大小

    Returns:
        导入统计信息
    """
    # 加载文档 ID 列表
    qrels_path = Path("data/dureader_5k/qrels.tsv")
    doc_ids = set()
    with open(qrels_path, encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                doc_ids.add(parts[1])

    print(f"从 qrels 提取到 {len(doc_ids)} 个文档 ID")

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

    # 初始化本地 embedder
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024
    s.embedder.device = "cpu"
    model_path = Path("C:/tmp/bge-m3-local")
    if model_path.exists():
        s.embedder.model = str(model_path)

    print("加载本地 BGE-M3 embedder...")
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
    docs_to_ingest = list(corpus_map.values())[:limit]

    print(f"准备导入 {len(docs_to_ingest)} 个文档...")

    for doc in docs_to_ingest:
        doc_id = doc.get("_id")
        text = doc.get("text") or doc.get("contents") or doc.get("content", "")

        if doc_id and text:
            chunk = Chunk(
                chunk_id=f"{doc_id}_0",
                doc_id=doc_id,
                tenant_id="dureader_5k",
                content=text,
                meta={"source": f"dureader_5k://{doc_id}"},
            )
            batch_chunks.append(chunk)
            batch_texts.append(text)

        if len(batch_chunks) >= batch_size:
            vectors = embedder.embed(batch_texts)
            milvus.upsert(batch_chunks, vectors)
            total_ingested += len(batch_chunks)

            elapsed = time.time() - start_time
            rate = total_ingested / elapsed if elapsed > 0 else 0
            print(f"[{total_ingested}/{len(docs_to_ingest)}] "
                  f"速率: {rate:.2f} 篇/秒")

            batch_texts = []
            batch_chunks = []

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        total_ingested += len(batch_chunks)

    elapsed = time.time() - start_time
    print(f"\n完成！共导入 {total_ingested} 篇文档，耗时 {elapsed:.2f} 秒")
    print(f"平均速率: {total_ingested/elapsed:.2f} 篇/秒")

    return {
        "total": total_ingested,
        "elapsed_seconds": elapsed,
        "rate_per_second": total_ingested / elapsed,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="导入 DuReader 5K 子集到 Milvus")
    parser.add_argument("--limit", type=int, default=5000, help="导入文档数量")
    parser.add_argument("--collection", type=str, default="dureader_small", help="Collection 名称")
    parser.add_argument("--batch", type=int, default=50, help="批量处理大小")

    args = parser.parse_args()

    result = ingest_dureader_5k(
        limit=args.limit,
        collection_name=args.collection,
        batch_size=args.batch,
    )
    print(f"\n结果: {result}")