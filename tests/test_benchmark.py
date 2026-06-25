"""Benchmark 与端到端评估测试。"""

from __future__ import annotations

import pytest

from standard_rag import RAGClient
from standard_rag.config import Settings
from standard_rag.evaluate.benchmarks.mini import MiniBenchmark
from standard_rag.evaluate.runner import EvalRunner


def _client() -> RAGClient:
    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 64
    return RAGClient(settings=s)


def test_mini_benchmark_loads():
    bm = MiniBenchmark()
    corpus, queries, qrels = bm.load()
    assert len(corpus) == 6
    assert len(queries) == 5
    assert qrels["q1"] == ["d_rag_001"]


def test_mini_benchmark_to_samples():
    bm = MiniBenchmark()
    samples = bm.to_samples()
    assert len(samples) >= 5
    # q3 有 2 个 positive，应产生 2 条样本
    q3_samples = [s for s in samples if s.query_id == "q3"]
    assert len(q3_samples) == 2


def test_end_to_end_eval_with_mini_benchmark():
    """端到端：用 mini benchmark 灌库 → 跑 EvalRunner → 验证指标。"""
    client = _client()
    bm = MiniBenchmark()
    corpus, queries, qrels = bm.load()

    # 灌库：每个 doc 作为独立 Document
    from standard_rag.core.types import Document
    for doc_id, text in corpus.items():
        doc = Document(
            doc_id=doc_id, source=f"mini://{doc_id}", mime="text/plain",
            content=text, tenant_id="eval",
        )
        client.ingest_pipeline.ingest_document(doc)

    # 构造 golden samples
    from standard_rag.evaluate.dataset import GoldenSample
    samples = [
        GoldenSample(
            query_id=qid, query=q, positive_doc_ids=qrels[qid],
        )
        for qid, q in queries.items()
    ]

    runner = EvalRunner(
        retriever=client.retriever, samples=samples, top_k=5, tenant_id="eval",
    )
    report = runner.run()
    assert report.num_samples == 5
    # mini benchmark 设计为可被召回，recall 应较高
    assert report.recall_at_5 > 0.3, f"recall@5={report.recall_at_5} 过低"
    md = report.to_markdown()
    assert "recall_at_5" in md


def test_downloader_mini():
    from standard_rag.evaluate.downloader import download_benchmark, is_cached
    p = download_benchmark("mini")
    assert p.exists()
    assert is_cached("mini")


def test_downloader_unknown_raises():
    from standard_rag.evaluate.downloader import download_benchmark
    with pytest.raises(NotImplementedError):
        download_benchmark("beir/scifact")
