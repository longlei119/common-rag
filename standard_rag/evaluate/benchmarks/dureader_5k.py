"""DuReader 5K 子集 benchmark。

基于已灌入的 5000 篇文档筛选出的有效测试查询（1055 条）。
"""

from __future__ import annotations

from pathlib import Path

from standard_rag.evaluate.benchmarks.beir import BeirAdapter


class DuReader5kBenchmark(BeirAdapter):
    """DuReader 5K 子集（5000 docs / 1055 queries）。

    测试集存放在项目 data/dureader_5k/ 目录。
    """

    name = "dureader_5k"

    def __init__(self) -> None:
        local_dir = str(Path("data/dureader_5k").resolve())
        super().__init__(local_dir=local_dir, name=self.name)

    def load(self) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
        """加载测试数据。

        Returns:
            corpus: 空（使用已灌入的 Milvus 数据）
            queries: 从原 dureader 读取
            qrels: 从本地 dureader_5k/qrels.tsv 读取
        """
        # queries 从原 dureader 缓存读取
        cache_dir = Path.home() / ".cache" / "standard-rag" / "benchmarks" / "dureader"
        queries_path = cache_dir / "queries.jsonl"
        if not queries_path.exists():
            raise NotImplementedError(
                f"benchmark '{self.name}' requires DuReader queries at {queries_path}. "
                "Run downloader.download_benchmark('dureader') or place the cached file manually."
            )
        queries = {}
        import json
        with open(queries_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                queries[item["_id"]] = item["text"]

        # qrels 从本地筛选后的文件读取
        qrels = {}
        qrels_path = Path(self.local_dir) / "qrels.tsv"
        if not qrels_path.exists():
            raise NotImplementedError(
                f"benchmark '{self.name}' requires qrels at {qrels_path}. "
                "Create data/dureader_5k/qrels.tsv before running retrieval evaluation."
            )
        with open(qrels_path, "r", encoding="utf-8") as f:
            next(f)  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    qid, doc_id, score = parts[0], parts[1], int(parts[2])
                    if score > 0:
                        if qid not in qrels:
                            qrels[qid] = []
                        qrels[qid].append(doc_id)

        # corpus 为空（使用已灌入的向量数据）
        corpus = {}

        return corpus, queries, qrels
