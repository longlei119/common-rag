"""benchmark 一键下载器。

设计文档 §4 第 134 行 + §5 第 31 行。
- 缓存路径：$STDRAG_CACHE_DIR 或 ~/.cache/standard-rag/benchmarks/
- 支持的 benchmark：
  - mini: 内置样本，无需下载（直接创建空目录 + manifest）
  - mteb_zh / dureader: 远程数据集，需联网下载（v0.2 接入 HuggingFace）
- 功能：
  - 断点续传：已下载文件跳过
  - 校验和：manifest.json 记录文件 SHA256
  - 幂等：重复调用不报错
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

# 已知 benchmark 注册表：name -> (远程来源 URL or None, 说明)
_KNOWN_BENCHMARKS: dict[str, dict] = {
    "mini": {
        "source": None,  # 内置，无需下载
        "description": "内置 mini benchmark，无外部依赖",
    },
    "mteb_zh": {
        "source": "https://huggingface.co/datasets/mteb/t2retrieval",
        "description": "MTEB 中文检索子集（BEIR 格式）",
    },
    "dureader": {
        "source": "https://huggingface.co/datasets/BeIR/dureader",
        "description": "百度 DuReader（BEIR 格式）",
    },
}


def cache_dir() -> Path:
    import os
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
            for f in files
        ],
    }
    (p / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    return p


def download_benchmark(name: str) -> Path:
    """下载 benchmark 到缓存目录，返回目录路径。

    - mini: 直接创建空目录 + manifest（内置）
    - mteb_zh / dureader: v0.2 接入 HuggingFace；当前若未缓存则抛 NotImplementedError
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
        # 内置：写一个占位 README + manifest
        readme = p / "README.md"
        if not readme.exists():
            readme.write_text(
                f"# mini benchmark\n\n内置样本，无需下载。由 MiniBenchmark 类直接提供。\n",
                encoding="utf-8",
            )
        _write_manifest(n, [readme])
        return p

    # mteb_zh / dureader: 远程下载（v0.2 实现）
    raise NotImplementedError(
        f"benchmark '{n}' 远程下载尚未实现（v0.2 计划接入 HuggingFace datasets）。"
        f"请手动下载 BEIR 格式数据并放置到：{p}\n"
        f"参考来源：{_KNOWN_BENCHMARKS[n]['source']}"
    )


def list_known_benchmarks() -> list[str]:
    """已知 benchmark 列表。"""
    return list(_KNOWN_BENCHMARKS)
