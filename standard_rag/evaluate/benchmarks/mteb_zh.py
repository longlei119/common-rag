"""MTEB 中文检索 benchmark 适配器。

数据结构与 BEIR 一致（corpus.jsonl / queries.jsonl / qrels/test.tsv），
缓存在 ~/.cache/standard-rag/benchmarks/mteb_zh/。
未缓存时由 downloader 触发下载；当前未实现远程下载，会抛 NotImplementedError 提示手动放置。
"""

from __future__ import annotations

from standard_rag.evaluate.benchmarks.beir import BeirAdapter
from standard_rag.evaluate.downloader import benchmark_path, is_cached


class MtebZhBenchmark(BeirAdapter):
    """MTEB 中文子集（如 T2Retrieval / CMedQAv1 / DuRetrieval）。

    复用 BeirAdapter 的解析逻辑；区别仅在 name 与缓存路径。
    构造时不校验缓存；load() 时才校验，便于 registry 与类型检查。
    """

    name = "mteb_zh"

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
