"""benchmark 工厂：按名解析到对应适配器。"""

from __future__ import annotations

from standard_rag.evaluate.benchmarks.base import BenchmarkDataset
from standard_rag.evaluate.benchmarks.beir import BeirAdapter
from standard_rag.evaluate.benchmarks.beir_scifact import BeirScifactBenchmark
from standard_rag.evaluate.benchmarks.dureader import DuReaderBenchmark
from standard_rag.evaluate.benchmarks.dureader_5k import DuReader5kBenchmark
from standard_rag.evaluate.benchmarks.mini import MiniBenchmark
from standard_rag.evaluate.benchmarks.mteb_zh import MtebZhBenchmark


def build_benchmark(name: str, **kwargs) -> BenchmarkDataset | None:
    """按名构建 benchmark 适配器。

    - mini: 内置样本，无外部依赖
    - scifact: BEIR 官方 scifact，需先 downloader.download_benchmark('scifact') 下载
    - mteb_zh / dureader: 需先 downloader.download_benchmark(name) 下载缓存
    - beir: 通用 BEIR 适配器，需传 local_dir
    - unknown: 返回 None
    """
    n = name.lower()
    if n == "mini":
        return MiniBenchmark()
    if n == "scifact":
        return BeirScifactBenchmark()
    if n == "mteb_zh":
        return MtebZhBenchmark()
    if n == "dureader":
        return DuReaderBenchmark()
    if n == "dureader_5k":
        return DuReader5kBenchmark()
    if n == "beir":
        if "local_dir" not in kwargs:
            return None
        return BeirAdapter(**kwargs)
    return None
