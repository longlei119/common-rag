"""自定义业务 benchmark：直接接收 corpus/queries/qrels 字典。"""

from __future__ import annotations

from standard_rag.evaluate.benchmarks.base import BenchmarkDataset


class CustomBenchmark(BenchmarkDataset):
    """业务自带样本（金融/法律/技术文档）。

    用于：在公开 benchmark 之外，挂接业务标注数据评估。
    """

    def __init__(
        self,
        corpus: dict[str, str],
        queries: dict[str, str],
        qrels: dict[str, list[str]],
        name: str = "custom",
    ) -> None:
        self._corpus = dict(corpus)
        self._queries = dict(queries)
        self._qrels = {k: list(v) for k, v in qrels.items()}
        self.name = name

    def load(self) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
        return dict(self._corpus), dict(self._queries), {k: list(v) for k, v in self._qrels.items()}
