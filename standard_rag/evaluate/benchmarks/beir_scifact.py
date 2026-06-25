"""BEIR scifact benchmark 适配器。

scifact 是 BEIR 官方小数据集（5183 corpus / 1109 queries / 1258 qrels），
RAG 评估的事实标准。本类从本地缓存加载 BEIR 格式数据。
下载由 downloader.download_benchmark('scifact') 完成（HuggingFace datasets）。
"""

from __future__ import annotations

from standard_rag.evaluate.benchmarks.beir import BeirAdapter
from standard_rag.evaluate.downloader import benchmark_path


class BeirScifactBenchmark(BeirAdapter):
    """BEIR scifact 数据集。

    复用 BeirAdapter 解析；缓存路径由 downloader 管理。
    """

    name = "scifact"

    def __init__(self) -> None:
        super().__init__(local_dir=str(benchmark_path(self.name)), name=self.name)

    def _load_qrels(self) -> dict[str, list[str]]:
        """scifact 的 qrels test.tsv 列名是 query-id / corpus-id，统一转字符串。"""
        import json
        from pathlib import Path
        out: dict[str, list[str]] = {}
        path = Path(self.local_dir) / "qrels" / "test.tsv"
        if not path.exists():
            return out
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, doc_id = str(parts[0]), str(parts[1])
                out.setdefault(qid, []).append(doc_id)
        return out
