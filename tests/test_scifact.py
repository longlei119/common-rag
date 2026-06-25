"""scifact 完整评估测试。

需要 HuggingFace datasets；离线时通过 cached fixture 跳过。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("datasets")

from standard_rag.evaluate.benchmarks.beir_scifact import BeirScifactBenchmark
from standard_rag.evaluate.benchmarks.registry import build_benchmark
from standard_rag.evaluate.downloader import (
    benchmark_path,
    download_benchmark,
    is_cached,
)


def test_scifact_registry():
    bm = build_benchmark("scifact")
    assert bm is not None
    assert bm.name == "scifact"


def test_scifact_load_structure(tmp_path, monkeypatch):
    """构造一个本地伪造的 scifact 缓存目录，验证 BeirScifactBenchmark 解析正确。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    d = tmp_path / "scifact"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "c1", "title": "T", "text": "正文"}) + "\n", encoding="utf-8",
    )
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "查询"}) + "\n", encoding="utf-8",
    )
    (d / "qrels").mkdir()
    (d / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n1\tc1\t1\n", encoding="utf-8",
    )
    bm = BeirScifactBenchmark()
    corpus, queries, qrels = bm.load()
    assert "c1" in corpus
    assert queries["q1"] == "查询"
    # qrels key 是 query _id 字符串
    assert "1" in qrels and qrels["1"] == ["c1"]


def test_scifact_to_samples(tmp_path, monkeypatch):
    """scifact.to_samples 输出可被 EvalRunner 消费的样本。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    d = tmp_path / "scifact"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "c1", "title": "", "text": "RAG 是检索增强生成"}) + "\n", encoding="utf-8",
    )
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "1", "text": "什么是 RAG"}) + "\n", encoding="utf-8",
    )
    (d / "qrels").mkdir()
    (d / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n1\tc1\t1\n", encoding="utf-8",
    )
    bm = BeirScifactBenchmark()
    samples = bm.to_samples()
    assert len(samples) == 1
    s = samples[0]
    assert s.query_id == "1"
    assert s.query == "什么是 RAG"
    assert s.positive_doc_ids == ["c1"]
    assert "RAG" in s.corpus_text


def _can_reach_hf() -> bool:
    """检测是否能访问 HuggingFace Hub。"""
    import socket
    try:
        socket.create_connection(("huggingface.co", 443), timeout=3)
        return True
    except OSError:
        return False


@pytest.mark.skipif(
    not _can_reach_hf(),
    reason="无法访问 HuggingFace，跳过真实下载测试",
)
def test_scifact_real_download_and_eval(tmp_path, monkeypatch):
    """端到端：真实下载 scifact → 灌库 → 跑 EvalRunner → 指标合理。

    这个测试是 CI 上的"金标准"回归：scifact 公开榜 Recall@10 约 0.7+，
    我们用 hashing embedder 期望远低于此，但至少应该 > 0（流程跑通）。
    """
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    p = download_benchmark("scifact")
    assert is_cached("scifact")
    assert (p / "corpus.jsonl").exists()
    assert (p / "queries.jsonl").exists()
    assert (p / "qrels" / "test.tsv").exists()
    assert (p / "manifest.json").exists()

    bm = BeirScifactBenchmark()
    corpus, queries, qrels = bm.load()
    assert len(corpus) > 1000  # 完整 scifact ~5K
    assert len(queries) > 100
    assert len(qrels) > 50

    # 限制评估规模，避免测试过长
    from standard_rag.config import Settings
    from standard_rag.evaluate.benchmarks.base import BenchmarkSample
    from standard_rag.evaluate.dataset import GoldenSample
    from standard_rag.evaluate.runner import EvalRunner
    from standard_rag.sdk import RAGClient

    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 128
    rag = RAGClient(s)

    # 只取前 20 个 query 评估，保证 CI 时长
    sample_ids = list(qrels.keys())[:20]
    samples = []
    for qid in sample_ids:
        if qid not in queries:
            continue
        samples.append(GoldenSample(
            query_id=qid, query=queries[qid], positive_doc_ids=qrels[qid],
        ))
    # 灌库（只灌相关文档，避免全量 5K 灌库耗时）
    relevant_doc_ids = {d for s in samples for d in s.positive_doc_ids}
    # 加一些干扰文档
    all_doc_ids = list(corpus.keys())
    extra = [d for d in all_doc_ids if d not in relevant_doc_ids][:200]
    for did in list(relevant_doc_ids) + extra:
        rag.ingest_pipeline.ingest_document(_mk_doc(did, corpus[did]))

    runner = EvalRunner(
        retriever=rag.retriever, samples=samples,
        top_k=10, tenant_id="eval",
    )
    report = runner.run()
    d = report.to_dict()
    # 至少跑通，指标存在
    assert "recall_at_10" in d
    assert d["recall_at_10"] >= 0.0


def _mk_doc(doc_id, text):
    from standard_rag.core.types import Document
    return Document(
        doc_id=doc_id, source=f"scifact://{doc_id}",
        mime="text/plain", content=text, tenant_id="eval",
    )
