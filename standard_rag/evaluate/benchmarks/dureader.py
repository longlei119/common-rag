"""DuReader benchmark 适配器。

数据结构与 BEIR 一致；缓存在 ~/.cache/standard-rag/benchmarks/dureader/。
"""

from __future__ import annotations

from standard_rag.evaluate.benchmarks.beir import BeirAdapter
from standard_rag.evaluate.downloader import benchmark_path, is_cached


class DuReaderBenchmark(BeirAdapter):
    """百度 DuReader 中文阅读理解 / 检索数据集（BEIR 格式）。"""

    name = "dureader"

    def __init__(self) -> None:
        super().__init__(local_dir=str(benchmark_path(self.name)), name=self.name)

    def load(self) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
        p = benchmark_path(self.name)
        if not (p / "corpus.jsonl").exists():
            raise NotImplementedError(
                f"benchmark '{self.name}' 未缓存；请通过 downloader.download_benchmark('{self.name}') "
                f"下载，或手动放置 BEIR 格式数据到 {p}"
            )
        return super().load()
