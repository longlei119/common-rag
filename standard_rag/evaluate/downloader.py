"""benchmark 一键下载器。

v0.1：mini benchmark 无需下载；BEIR 等远程数据集预留接口，需联网时由子类实现。
下载缓存路径：~/.cache/standard-rag/benchmarks/<name>/
"""

from __future__ import annotations

import os
from pathlib import Path


def cache_dir() -> Path:
    base = os.environ.get("STDRAG_CACHE_DIR")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "standard-rag" / "benchmarks"


def benchmark_path(name: str) -> Path:
    return cache_dir() / name


def is_cached(name: str) -> bool:
    return benchmark_path(name).exists()


def download_benchmark(name: str) -> Path:
    """下载 benchmark。v0.1 仅支持 mini（无需下载）。"""
    name = name.lower()
    if name == "mini":
        p = benchmark_path("mini")
        p.mkdir(parents=True, exist_ok=True)
        return p
    raise NotImplementedError(
        f"benchmark '{name}' 暂不支持在线下载；v0.1 仅内置 mini。"
        f"BEIR/DuReader 请手动放置到 {benchmark_path(name)}"
    )
