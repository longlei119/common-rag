"""benchmark 一键下载器。

设计文档 §4 第 134 行 + §5 第 31 行。
- 缓存路径：$STDRAG_CACHE_DIR 或 ~/.cache/standard-rag/benchmarks/
- 支持的 benchmark：
  - mini: 内置样本，无需下载（直接创建空目录 + manifest）
  - scifact: BEIR 官方 scifact（HuggingFace datasets 真实下载，~3MB，5K corpus / 1K queries / 1K qrels）
  - dureader: BEIR/DuReader 中文检索（HuggingFace datasets 真实下载，~300MB，10万+ corpus）
  - mteb_zh: 远程数据集（保留接口，需手动放置）
- 功能：
  - 断点续传：已下载且 manifest 完整则跳过
  - 校验和：manifest.json 记录文件 SHA256
  - 幂等：重复调用不报错
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

# 已知 benchmark 注册表
_KNOWN_BENCHMARKS: dict[str, dict] = {
    "mini": {
        "source": None,
        "description": "内置 mini benchmark，无外部依赖",
    },
    "scifact": {
        "source": "https://huggingface.co/datasets/BeIR/scifact",
        "description": "BEIR 官方 scifact（5183 docs / 1109 queries / 1258 qrels）",
        "hf_corpus": ("BeIR/scifact", "corpus"),
        "hf_queries": ("BeIR/scifact", "queries"),
        "hf_qrels": "BeIR/scifact-qrels",
    },
    "mteb_zh": {
        "source": "https://huggingface.co/datasets/mteb/t2retrieval",
        "description": "MTEB 中文检索子集（BEIR 格式）",
    },
    "dureader": {
        "source": "https://huggingface.co/datasets/BeIR/dureader",
        "description": "百度 DuReader（BEIR 格式，~300MB，10万+ corpus）",
        "hf_corpus": ("BeIR/dureader", "corpus"),
        "hf_queries": ("BeIR/dureader", "queries"),
        "hf_qrels": "BeIR/dureader-qrels",
    },
}


def cache_dir() -> Path:
    base = os.environ.get("STDRAG_CACHE_DIR")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "standard-rag" / "benchmarks"


def benchmark_path(name: str) -> Path:
    return cache_dir() / name.lower()


def is_cached(name: str) -> bool:
    """是否已下载（含 manifest.json 视为完成）。"""
    p = benchmark_path(name)
    return p.exists() and (p / "manifest.json").exists()


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_manifest(name: str, files: list[Path]) -> Path:
    p = benchmark_path(name)
    p.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": name,
        "source": _KNOWN_BENCHMARKS.get(name, {}).get("source"),
        "description": _KNOWN_BENCHMARKS.get(name, {}).get("description"),
        "downloaded_at": time.time(),
        "files": [
            {
                "path": str(f.relative_to(p)),
                "size": f.stat().st_size,
                "sha256": _sha256_of_file(f),
            }
            for f in files if f.exists()
        ],
    }
    (p / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    return p


def _download_scifact(target: Path) -> list[Path]:
    """从 HuggingFace 下载 scifact 并转成 BEIR 格式。

    输出文件：corpus.jsonl / queries.jsonl / qrels/test.tsv
    """
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset

    info = _KNOWN_BENCHMARKS["scifact"]
    files: list[Path] = []

    # 1) corpus.jsonl
    corpus_ds = load_dataset(info["hf_corpus"][0], info["hf_corpus"][1])["corpus"]
    corpus_path = target / "corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for row in corpus_ds:
            f.write(json.dumps({
                "_id": str(row["_id"]),
                "title": row.get("title", "") or "",
                "text": row.get("text", "") or "",
            }, ensure_ascii=False) + "\n")
    files.append(corpus_path)

    # 2) queries.jsonl
    queries_ds = load_dataset(info["hf_queries"][0], info["hf_queries"][1])["queries"]
    queries_path = target / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        for row in queries_ds:
            f.write(json.dumps({
                "_id": str(row["_id"]),
                "text": row.get("text", "") or "",
            }, ensure_ascii=False) + "\n")
    files.append(queries_path)

    # 3) qrels/test.tsv
    qrels_ds = load_dataset(info["hf_qrels"])
    qrels_dir = target / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = qrels_dir / "test.tsv"
    with open(qrels_path, "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for split in ("test", "train"):
            if split not in qrels_ds:
                continue
            for row in qrels_ds[split]:
                qid = str(row["query-id"])
                cid = str(row["corpus-id"])
                score = int(row.get("score", 1) or 1)
                f.write(f"{qid}\t{cid}\t{score}\n")
    files.append(qrels_path)

    return files


def _download_dureader(target: Path) -> list[Path]:
    """从 HuggingFace 下载 BEIR/DuReader 中文检索数据集。

    ~300MB，10万+ corpus。下载耗时长，建议 STDRAG_CACHE_DIR 指向持久目录。
    """
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset

    info = _KNOWN_BENCHMARKS["dureader"]
    files: list[Path] = []

    # 1) corpus.jsonl（10万+ 行，流式写入）
    corpus_ds = load_dataset(info["hf_corpus"][0], info["hf_corpus"][1])["corpus"]
    corpus_path = target / "corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for row in corpus_ds:
            f.write(json.dumps({
                "_id": str(row["_id"]),
                "title": row.get("title", "") or "",
                "text": row.get("text", "") or "",
            }, ensure_ascii=False) + "\n")
    files.append(corpus_path)

    # 2) queries.jsonl
    queries_ds = load_dataset(info["hf_queries"][0], info["hf_queries"][1])["queries"]
    queries_path = target / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        for row in queries_ds:
            f.write(json.dumps({
                "_id": str(row["_id"]),
                "text": row.get("text", "") or "",
            }, ensure_ascii=False) + "\n")
    files.append(queries_path)

    # 3) qrels/test.tsv
    qrels_ds = load_dataset(info["hf_qrels"])
    qrels_dir = target / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = qrels_dir / "test.tsv"
    with open(qrels_path, "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for split in ("test", "train"):
            if split not in qrels_ds:
                continue
            for row in qrels_ds[split]:
                qid = str(row["query-id"])
                cid = str(row["corpus-id"])
                score = int(row.get("score", 1) or 1)
                f.write(f"{qid}\t{cid}\t{score}\n")
    files.append(qrels_path)

    return files


def download_benchmark(name: str) -> Path:
    """下载 benchmark 到缓存目录，返回目录路径。

    - mini: 内置，写占位 README + manifest
    - scifact: HuggingFace datasets 真实下载，转 BEIR 格式
    - dureader: HuggingFace datasets 真实下载，~300MB 中文检索
    - mteb_zh: 远程下载未实现，抛 NotImplementedError
    - 未知: NotImplementedError
    """
    n = name.lower()
    if n not in _KNOWN_BENCHMARKS:
        raise NotImplementedError(
            f"benchmark '{name}' 未知；已知：{list(_KNOWN_BENCHMARKS)}"
        )

    p = benchmark_path(n)
    p.mkdir(parents=True, exist_ok=True)

    # 已下载且 manifest 完整 → 幂等返回
    if is_cached(n):
        return p

    if n == "mini":
        readme = p / "README.md"
        if not readme.exists():
            readme.write_text(
                f"# mini benchmark\n\n内置样本，无需下载。由 MiniBenchmark 类直接提供。\n",
                encoding="utf-8",
            )
        _write_manifest(n, [readme])
        return p

    if n == "scifact":
        files = _download_scifact(p)
        _write_manifest(n, files)
        return p

    if n == "dureader":
        files = _download_dureader(p)
        _write_manifest(n, files)
        return p

    # mteb_zh: 远程下载（后续接入）
    raise NotImplementedError(
        f"benchmark '{n}' 远程下载尚未实现。"
        f"请手动下载 BEIR 格式数据并放置到：{p}\n"
        f"参考来源：{_KNOWN_BENCHMARKS[n]['source']}"
    )


def list_known_benchmarks() -> list[str]:
    """已知 benchmark 列表。"""
    return list(_KNOWN_BENCHMARKS)
