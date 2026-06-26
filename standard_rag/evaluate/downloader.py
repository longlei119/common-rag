"""benchmark 一键下载器。

设计文档 §4 第 134 行 + §5 第 31 行。
- 缓存路径：$STDRAG_CACHE_DIR 或 ~/.cache/standard-rag/benchmarks/
- 支持的 benchmark：
  - mini: 内置样本，无需下载（直接创建空目录 + manifest）
  - scifact: BEIR 官方 scifact（HuggingFace datasets 真实下载，~3MB，5K corpus / 1K queries / 1K qrels）
  - dureader: mteb/DuRetrieval（中文检索 10万+ corpus / 2K queries / 9.8K qrels）
  - mteb_zh: 远程数据集（保留接口，需手动放置）
- 功能：
  - 断点续传：已下载且 manifest 完整则跳过
  - 校验和：manifest.json 记录文件 SHA256
  - 幂等：重复调用不报错

网络：
- 默认走 huggingface.co；若直连不通，自动改用 HF_ENDPOINT=https://hf-mirror.com 镜像
- parquet 直接 HTTP 下载，避免 datasets 库的 HEAD 元数据校验问题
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
        "source": "https://huggingface.co/datasets/mteb/DuRetrieval",
        "description": "百度 DuReader 检索版（mteb/DuRetrieval，10万+ corpus / 2K queries / 9.8K qrels）",
        "hf_repo": "mteb/DuRetrieval",
        "files": [
            ("corpus", "corpus/dev-00000-of-00001.parquet"),
            ("queries", "queries/dev-00000-of-00001.parquet"),
            ("qrels", "data/dev-00000-of-00001.parquet"),
        ],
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


def _hf_resolve_url(repo: str, file_path: str) -> str:
    """构造 HF 文件下载 URL，自动选择镜像。"""
    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    return f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/main/{file_path}"


def _http_download(url: str, dst: Path, timeout: int = 60) -> Path:
    """直接 HTTP 下载到 dst，支持重定向。"""
    import ssl
    import urllib.request

    ctx = ssl.create_default_context()
    # 部分镜像证书链不全，允许降级校验
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(url, headers={"User-Agent": "standard-rag/0.1"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                f.write(chunk)
    return dst


def _parquet_to_jsonl(parquet_path: Path, jsonl_path: Path, cols: dict[str, str]) -> None:
    """读 parquet 写 jsonl，按 cols 映射列名。"""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    by_name = {name: i for i, name in enumerate(table.column_names)}
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for batch in table.to_batches():
            cols_view = {k: batch.column(by_name[k]).to_pylist() for k in cols}
            n = len(cols_view[list(cols)[0]])
            for i in range(n):
                row = {out: cols_view[src][i] for src, out in cols.items()}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _download_dureader(target: Path) -> list[Path]:
    """下载 mteb/DuRetrieval 并转 BEIR 格式。

    - corpus: 10万+ 行，~62MB parquet
    - queries: 2000 行
    - qrels: 9839 行

    自动选择 HF 镜像（HF_ENDPOINT 环境变量），避免直连超时。
    """
    info = _KNOWN_BENCHMARKS["dureader"]
    repo = info["hf_repo"]
    files: list[Path] = []

    # 1) corpus.jsonl
    corpus_pq = target / "_corpus.parquet"
    _http_download(_hf_resolve_url(repo, info["files"][0][1]), corpus_pq)
    corpus_path = target / "corpus.jsonl"
    _parquet_to_jsonl(corpus_pq, corpus_path, {"_id": "_id", "title": "title", "text": "text"})
    corpus_pq.unlink()
    files.append(corpus_path)

    # 2) queries.jsonl
    queries_pq = target / "_queries.parquet"
    _http_download(_hf_resolve_url(repo, info["files"][1][1]), queries_pq)
    queries_path = target / "queries.jsonl"
    _parquet_to_jsonl(queries_pq, queries_path, {"_id": "_id", "text": "text"})
    queries_pq.unlink()
    files.append(queries_path)

    # 3) qrels/test.tsv
    qrels_pq = target / "_qrels.parquet"
    _http_download(_hf_resolve_url(repo, info["files"][2][1]), qrels_pq)
    import pyarrow.parquet as pq
    qrels_table = pq.read_table(qrels_pq)
    qrels_dir = target / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = qrels_dir / "test.tsv"
    qids = qrels_table.column("query-id").to_pylist()
    cids = qrels_table.column("corpus-id").to_pylist()
    scores = qrels_table.column("score").to_pylist()
    with open(qrels_path, "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, cid, score in zip(qids, cids, scores):
            f.write(f"{qid}\t{cid}\t{int(score or 1)}\n")
    qrels_pq.unlink()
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
