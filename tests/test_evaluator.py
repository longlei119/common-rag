"""评估指标与 EvalRunner 测试。"""

from __future__ import annotations

import pytest

from standard_rag.core.types import Chunk, Query, RetrievalResult
from standard_rag.evaluate.metrics import (
    ndcg_at_k,
    mrr_at_k,
    recall_at_k,
)
from standard_rag.evaluate.runner import EvalReport, EvalRunner
from standard_rag.evaluate.dataset import GoldenSample, load_golden_dataset


def _result(doc_id: str, score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(chunk_id=f"{doc_id}#1", doc_id=doc_id, tenant_id="t1",
                    content="x", tokens=1),
        score=score,
    )


# ---- 指标 ----

def test_recall_at_k():
    results = [_result("d1", 0.9), _result("d2", 0.8), _result("d3", 0.7)]
    assert recall_at_k(results, positive_doc_ids=["d1"], k=3) == 1.0
    assert recall_at_k(results, positive_doc_ids=["d1", "d2"], k=2) == 1.0
    assert recall_at_k(results, positive_doc_ids=["d4"], k=3) == 0.0
    assert recall_at_k(results, positive_doc_ids=["d1"], k=1) == 1.0


def test_mrr_at_k():
    results = [_result("d2", 0.9), _result("d1", 0.8)]
    assert mrr_at_k(results, positive_doc_ids=["d1"], k=2) == pytest.approx(0.5)
    assert mrr_at_k(results, positive_doc_ids=["d2"], k=2) == pytest.approx(1.0)
    assert mrr_at_k(results, positive_doc_ids=["d3"], k=2) == 0.0


def test_ndcg_at_k():
    # 排序: d1, d2, d3；relevant: d1, d3
    results = [_result("d1", 0.9), _result("d2", 0.8), _result("d3", 0.7)]
    # ideal 排序: d1, d3, d2 → DCG = 1/log2(2) + 1/log2(3)
    score = ndcg_at_k(results, positive_doc_ids=["d1", "d3"], k=3)
    assert 0.0 < score <= 1.0
    # 全相关 + 最优排序 → 1.0
    results2 = [_result("d1", 0.9), _result("d2", 0.8)]
    assert ndcg_at_k(results2, positive_doc_ids=["d1", "d2"], k=2) == pytest.approx(1.0)


# ---- golden dataset ----

def test_load_golden_dataset_from_dict():
    data = [
        {
            "query_id": "q1", "query": "什么是 RAG",
            "positive_doc_ids": ["d1", "d2"],
            "answer_ref": "RAG 是检索增强生成",
            "tags": ["多跳"], "language": "zh",
        }
    ]
    samples = load_golden_dataset(data)
    assert len(samples) == 1
    assert samples[0].query == "什么是 RAG"
    assert samples[0].positive_doc_ids == ["d1", "d2"]
    assert samples[0].language == "zh"


def test_load_golden_dataset_rejects_missing_field():
    with pytest.raises(ValueError):
        load_golden_dataset([{"query_id": "q1", "query": "x"}])


# ---- EvalRunner ----

def test_eval_runner_produces_report(tmp_path):
    """端到端：构造 fake retriever，跑 EvalRunner，验证报告字段。"""
    from standard_rag.evaluate.runner import EvalRunner

    samples = [
        GoldenSample(query_id="q1", query="RAG 是什么",
                     positive_doc_ids=["d1"], answer_ref="RAG 是检索增强生成"),
        GoldenSample(query_id="q2", query="向量库",
                     positive_doc_ids=["d3"], answer_ref="Milvus 是向量库"),
    ]

    # fake retriever：q1 命中 d1，q2 命中 d3
    class FakeRetriever:
        def __init__(self):
            self.calls = 0
        def retrieve(self, query):
            self.calls += 1
            if "RAG" in query.query:
                return [_result("d1", 0.9), _result("d2", 0.8)]
            return [_result("d3", 0.9), _result("d4", 0.7)]

    runner = EvalRunner(retriever=FakeRetriever(), samples=samples, top_k=5)
    report = runner.run()
    assert isinstance(report, EvalReport)
    assert report.num_samples == 2
    assert 0.0 <= report.recall_at_5 <= 1.0
    assert 0.0 <= report.mrr_at_10 <= 1.0
    assert report.latency_p50_ms >= 0
    # 至少一个样本命中
    assert report.recall_at_5 > 0.0
    # 报告可序列化
    d = report.to_dict()
    assert "recall_at_5" in d and "mrr_at_10" in d



def test_eval_report_markdown(tmp_path):
    from standard_rag.evaluate.runner import EvalReport
    r = EvalReport(
        num_samples=10, recall_at_5=0.8, recall_at_10=0.9,
        ndcg_at_10=0.75, mrr_at_10=0.7, latency_p50_ms=120, latency_p95_ms=180,
    )
    md = r.to_markdown()
    assert "recall_at_5" in md and "0.8000" in md
