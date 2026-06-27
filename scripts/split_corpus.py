"""将大文件拆分为多个小文件，便于多进程并行灌入。

用法:
    python scripts/split_corpus.py --input data/dureader_corpus.json --output data/dureader_split/ --chunks 10

这会将 10 万篇文档拆成 10 个文件，每个约 1 万篇。
然后可以启动多个进程并行灌入。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import time


def split_corpus(input_file: str, output_dir: str, num_chunks: int) -> list[str]:
    """将大 JSON 文件拆分为多个小文件。

    Args:
        input_file: 输入文件路径（JSON 数组格式）
        output_dir: 输出目录
        num_chunks: 拆分数量

    Returns:
        生成的文件路径列表
    """
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"读取 {input_path}...")
    with open(input_path, 'r', encoding='utf-8') as f:
        docs = json.load(f)

    total = len(docs)
    chunk_size = (total + num_chunks - 1) // num_chunks

    print(f"总文档数: {total}")
    print(f"拆分为 {num_chunks} 个文件，每个约 {chunk_size} 篇")

    output_files = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        chunk_docs = docs[start:end]

        output_file = output_path / f"corpus_{i:03d}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                "chunk_index": i,
                "total_chunks": num_chunks,
                "doc_count": len(chunk_docs),
                "doc_start_index": start,
                "documents": chunk_docs
            }, f, ensure_ascii=False)

        output_files.append(str(output_file))
        print(f"  写入 {output_file}: {len(chunk_docs)} 篇文档")

    # 写入元信息
    manifest = {
        "source_file": str(input_path),
        "total_docs": total,
        "num_chunks": num_chunks,
        "chunk_size": chunk_size,
        "chunk_files": output_files
    }
    manifest_file = output_path / "manifest.json"
    with open(manifest_file, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n完成！元信息: {manifest_file}")
    return output_files


def ingest_chunk(
    chunk_file: str,
    collection_prefix: str,
    chunk_index: int,
    batch_size: int = 10,
    max_text_length: int = 512,
) -> dict:
    """处理单个 chunk 文件，灌入 Milvus。

    Args:
        chunk_file: chunk 文件路径
        collection_prefix: Milvus collection 前缀
        chunk_index: chunk 索引（用于区分不同进程的进度）
        batch_size: 批量大小（建议 10-20，避免内存不足）
        max_text_length: 最大文本长度（超过则截断）

    Returns:
        处理结果
    """
    import json
    import time
    from pathlib import Path

    from standard_rag.config import Settings
    from standard_rag.core.types import Chunk
    from standard_rag.embedders import build_embedder
    from standard_rag.stores.vector.milvus import MilvusVectorStore

    # 初始化（每个进程独立初始化）
    s = Settings()
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024
    s.embedder.device = "cpu"
    # 使用本地模型，避免网络请求
    s.embedder.model = "C:/tmp/bge-m3-local"

    embedder = build_embedder(s)
    collection_name = f"{collection_prefix}default"
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name=collection_name,
        dim=s.embedder.dim,
    )

    # 读取 chunk
    with open(chunk_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    docs = data["documents"]
    doc_start = data["doc_start_index"]

    # 批量处理
    start_time = time.time()
    batch_texts = []
    batch_chunks = []
    ingested = 0

    for i, doc in enumerate(docs):
        doc_id = doc.get("_id") or doc.get("id")
        text = doc.get("text", "")

        if doc_id and text:
            # 截断超长文本，避免内存爆炸
            text = text[:max_text_length]
            chunk = Chunk(
                chunk_id=f"{doc_id}_0",
                doc_id=doc_id,
                tenant_id="dureader",
                content=text,
                meta={"source": f"dureader://{doc_id}"},
            )
            batch_chunks.append(chunk)
            batch_texts.append(text)

        if len(batch_chunks) >= batch_size:
            vectors = embedder.embed(batch_texts)
            milvus.upsert(batch_chunks, vectors)
            ingested += len(batch_chunks)
            batch_texts = []
            batch_chunks = []

    # 处理剩余
    if batch_chunks:
        vectors = embedder.embed(batch_texts)
        milvus.upsert(batch_chunks, vectors)
        ingested += len(batch_chunks)

    elapsed = time.time() - start_time
    return {
        "chunk_index": chunk_index,
        "chunk_file": chunk_file,
        "ingested": ingested,
        "elapsed_seconds": elapsed,
        "rate": ingested / elapsed if elapsed > 0 else 0,
    }


def parallel_ingest(
    chunk_dir: str,
    collection_prefix: str = "dureader_full_",
    num_workers: int = 4,
    batch_size: int = 100,
) -> dict:
    """多进程并行灌入。

    Args:
        chunk_dir: chunk 文件目录
        collection_prefix: Milvus collection 前缀
        num_workers: 并行进程数
        batch_size: 批量大小

    Returns:
        汇总结果
    """
    import json
    from pathlib import Path

    chunk_path = Path(chunk_dir)
    manifest_file = chunk_path / "manifest.json"

    with open(manifest_file, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    chunk_files = manifest["chunk_files"]
    total_docs = manifest["total_docs"]

    print(f"开始多进程灌入")
    print(f"  总文档数: {total_docs}")
    print(f"  Chunk 文件数: {len(chunk_files)}")
    print(f"  并行进程数: {num_workers}")
    print(f"  Collection: {collection_prefix}default")
    print()

    start_time = time.time()
    results = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for i, chunk_file in enumerate(chunk_files):
            future = executor.submit(
                ingest_chunk,
                chunk_file=chunk_file,
                collection_prefix=collection_prefix,
                chunk_index=i,
                batch_size=batch_size,
            )
            futures[future] = chunk_file

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"  [Chunk {result['chunk_index']}] 完成: {result['ingested']} 篇, "
                  f"耗时 {result['elapsed_seconds']:.1f}s, 速率 {result['rate']:.1f} 篇/秒")

    total_elapsed = time.time() - start_time
    total_ingested = sum(r["ingested"] for r in results)

    print(f"\n全部完成!")
    print(f"  总灌入: {total_ingested} 篇")
    print(f"  总耗时: {total_elapsed/60:.1f} 分钟")
    print(f"  整体速率: {total_ingested/total_elapsed:.1f} 篇/秒")

    return {
        "total_docs": total_docs,
        "total_ingested": total_ingested,
        "total_elapsed_seconds": total_elapsed,
        "overall_rate": total_ingested / total_elapsed,
        "chunk_results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="拆分 corpus 文件用于多进程并行灌入")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # split 子命令
    split_parser = subparsers.add_parser("split", help="拆分大文件")
    split_parser.add_argument("--input", required=True, help="输入 JSON 文件")
    split_parser.add_argument("--output", required=True, help="输出目录")
    split_parser.add_argument("--chunks", type=int, default=10, help="拆分数量")

    # ingest 子命令
    ingest_parser = subparsers.add_parser("ingest", help="多进程并行灌入")
    ingest_parser.add_argument("--chunk-dir", required=True, help="chunk 文件目录")
    ingest_parser.add_argument("--prefix", default="dureader_full_", help="Collection 前缀")
    ingest_parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    ingest_parser.add_argument("--batch", type=int, default=100, help="批量大小")

    args = parser.parse_args()

    if args.command == "split":
        split_corpus(args.input, args.output, args.chunks)
    elif args.command == "ingest":
        parallel_ingest(args.chunk_dir, args.prefix, args.workers, args.batch)
    else:
        parser.print_help()
