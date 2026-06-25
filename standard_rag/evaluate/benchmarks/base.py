"""Benchmark 抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class BenchmarkSample:
    query_id: str
    query: str
    positive_doc_ids: list[str]
    corpus_doc_id: str
    corpus_text: str


class BenchmarkDataset(ABC):
    """一个 benchmark = 一份 (corpus, queries, qrels)。
    corpus: {doc_id: text}
    queries: {query_id: query}
    qrels: {query_id: [doc_id, ...]}
    """

    name: str = "abstract"

    @abstractmethod
    def load(self) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
        """返回 (corpus, queries, qrels)。"""

    def to_samples(self) -> list[BenchmarkSample]:
        corpus, queries, qrels = self.load()
        samples: list[BenchmarkSample] = []
        for qid, q in queries.items():
            pos = qrels.get(qid, [])
            if not pos:
                continue
            for doc_id in pos:
                samples.append(BenchmarkSample(
                    query_id=qid, query=q,
                    positive_doc_ids=list(pos),
                    corpus_doc_id=doc_id,
                    corpus_text=corpus.get(doc_id, ""),
                ))
        return samples
