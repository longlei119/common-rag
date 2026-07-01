"""Benchmark 测试数据管理。

数据统一放在 benchmark_test_data/ 目录下：
  benchmark_test_data/
    dureader_5k/
      corpus.jsonl      # 文档
      queries.jsonl     # 问题
      qrels.tsv         # 标准答案
    dureader/
      corpus.jsonl
      queries.jsonl
      qrels.tsv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# 测试数据根目录
BENCHMARK_DATA_DIR = Path("benchmark_test_data")


def list_available_benchmarks() -> list[dict[str, Any]]:
    """扫描 benchmark_test_data 目录，列出可用的测试集。

    Returns:
        [{"name": "dureader_5k", "doc_count": 5000, "query_count": 1055, "loaded": True/False}, ...]
    """
    benchmarks = []

    if not BENCHMARK_DATA_DIR.exists():
        return benchmarks

    for subdir in BENCHMARK_DATA_DIR.iterdir():
        if not subdir.is_dir():
            continue

        name = subdir.name
        corpus_path = subdir / "corpus.jsonl"
        queries_path = subdir / "queries.jsonl"
        qrels_path = subdir / "qrels.tsv"

        # 检查必需文件是否存在
        if not (corpus_path.exists() and queries_path.exists() and qrels_path.exists()):
            continue

        # 统计数量
        doc_count = _count_lines(corpus_path)
        query_count = _count_lines(queries_path)

        benchmarks.append({
            "name": name,
            "path": str(subdir),
            "doc_count": doc_count,
            "query_count": query_count,
            "files": {
                "corpus": str(corpus_path),
                "queries": str(queries_path),
                "qrels": str(qrels_path),
            },
        })

    return benchmarks


def load_benchmark_data(name: str) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    """加载指定 benchmark 的数据。

    Args:
        name: benchmark 名称，如 "dureader_5k"

    Returns:
        (corpus, queries, qrels)
        corpus: {doc_id: text}
        queries: {query_id: query_text}
        qrels: {query_id: [doc_id, ...]}
    """
    benchmark_dir = BENCHMARK_DATA_DIR / name

    if not benchmark_dir.exists():
        raise FileNotFoundError(f"Benchmark '{name}' 不存在，目录: {benchmark_dir}")

    # 加载 corpus
    corpus = {}
    corpus_path = benchmark_dir / "corpus.jsonl"
    if corpus_path.exists():
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                doc_id = doc["_id"]
                text = doc.get("text") or doc.get("contents") or ""
                corpus[doc_id] = text

    # 加载 queries
    queries = {}
    queries_path = benchmark_dir / "queries.jsonl"
    if queries_path.exists():
        with open(queries_path, "r", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                queries[q["_id"]] = q["text"]

    # 加载 qrels
    qrels = {}
    qrels_path = benchmark_dir / "qrels.tsv"
    if qrels_path.exists():
        with open(qrels_path, "r", encoding="utf-8") as f:
            header = next(f, None)  # 跳过可能的 header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    qid, doc_id, score = parts[0], parts[1], int(parts[2])
                    if score > 0:
                        if qid not in qrels:
                            qrels[qid] = []
                        qrels[qid].append(doc_id)

    return corpus, queries, qrels


def _count_lines(path: Path) -> int:
    """统计文件行数。"""
    if not path.exists():
        return 0
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count