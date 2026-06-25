"""BEIR 适配器：从本地缓存或 HuggingFace datasets 加载。

v0.1 仅支持本地缓存格式（corpus.jsonl / queries.jsonl / qrels.jsonl）。
HuggingFace 在线下载由 downloader 负责，本类只负责解析。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from standard_rag.evaluate.benchmarks.base import BenchmarkDataset


class BeirAdapter(BenchmarkDataset):
    """加载 BEIR 格式数据集（本地目录）。

    目录结构：
      dir/
        corpus.jsonl     # {"_id": ..., "title": ..., "text": ...}
        queries.jsonl    # {"_id": ..., "text": ...}
        qrels/
          test.tsv       # query_id \t doc_id \t score
    """

    def __init__(self, local_dir: str, name: str = "beir") -> None:
        self.local_dir = Path(local_dir)
        self.name = name

    def load(self) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
        corpus = self._load_corpus()
        queries = self._load_queries()
        qrels = self._load_qrels()
        return corpus, queries, qrels

    def _load_corpus(self) -> dict[str, str]:
        path = self.local_dir / "corpus.jsonl"
        out: dict[str, str] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                doc_id = obj["_id"]
                title = obj.get("title", "")
                text = obj.get("text", "")
                out[doc_id] = f"{title}\n{text}" if title else text
        return out

    def _load_queries(self) -> dict[str, str]:
        path = self.local_dir / "queries.jsonl"
        out: dict[str, str] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                out[obj["_id"]] = obj.get("text", "")
        return out

    def _load_qrels(self) -> dict[str, list[str]]:
        path = self.local_dir / "qrels" / "test.tsv"
        out: dict[str, list[str]] = {}
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, doc_id, _ = parts[0], parts[1], parts[2]
                out.setdefault(qid, []).append(doc_id)
        return out
