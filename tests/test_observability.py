"""observability 测试：metrics 采集 + tracing span。"""

from __future__ import annotations

import time

import pytest

from standard_rag.observability.metrics import MetricsCollector
from standard_rag.observability.tracing import Span, Tracer


def test_metrics_initial_snapshot():
    m = MetricsCollector()
    snap = m.snapshot()
    assert snap["ingest_total"] == 0
    assert snap["duplicate_rate"] == 0.0
    assert snap["invalid_rate"] == 0.0
    assert snap["retrieve_p95_ms"] == 0.0
    assert snap["cache_hit_rate"] == 0.0


def test_metrics_record_ingest_duplicate():
    """skipped_duplicate=True 计入 duplicate_rate。"""
    from standard_rag.ingest.pipeline import IngestResult
    m = MetricsCollector()
    m.record_ingest(IngestResult(
        doc_id="d1", source="x", chunk_count=0, tenant_id="t1",
        skipped_duplicate=True, duplicate_of="d0",
    ))
    m.record_ingest(IngestResult(
        doc_id="d2", source="y", chunk_count=5, tenant_id="t1",
    ))
    snap = m.snapshot()
    assert snap["ingest_total"] == 2
    assert snap["ingest_duplicates"] == 1
    assert snap["duplicate_rate"] == 0.5


def test_metrics_record_ingest_invalid():
    """chunk_count=0 且非重复 → invalid（解析失败/切分为空）。"""
    from standard_rag.ingest.pipeline import IngestResult
    m = MetricsCollector()
    m.record_ingest(IngestResult(
        doc_id="d1", source="bad.pdf", chunk_count=0, tenant_id="t1",
    ))
    m.record_ingest(IngestResult(
        doc_id="d2", source="ok.md", chunk_count=3, tenant_id="t1",
    ))
    snap = m.snapshot()
    assert snap["ingest_invalid"] == 1
    assert snap["invalid_rate"] == 0.5


def test_metrics_record_query_latency_p95():
    """P95 retrieve 延迟分位计算。"""
    m = MetricsCollector()
    # 94 次 10ms + 6 次 1000ms → P95 落在长尾段
    for _ in range(94):
        m.record_query(query="q", latency_ms=10.0, retrieved_count=5)
    for _ in range(6):
        m.record_query(query="q", latency_ms=1000.0, retrieved_count=5)
    snap = m.snapshot()
    assert snap["query_total"] == 100
    assert snap["retrieve_p95_ms"] >= 900.0  # P95 应在长尾段
    assert snap["retrieve_p50_ms"] == 10.0


def test_metrics_record_query_cache_hit():
    m = MetricsCollector()
    m.record_query(query="q1", latency_ms=10.0, retrieved_count=3, cache_hit=True)
    m.record_query(query="q2", latency_ms=10.0, retrieved_count=3, cache_hit=False)
    snap = m.snapshot()
    assert snap["cache_hits"] == 1
    assert snap["query_total"] == 2
    assert snap["cache_hit_rate"] == 0.5


def test_metrics_record_query_noise():
    """retrieval_noise_rate = 低于 noise_score 阈值的命中占比。"""
    m = MetricsCollector(noise_score_threshold=0.3)
    # 4 条 score=0.5（信号），2 条 score=0.1（噪声）→ noise_rate = 2/6 = 0.333
    m.record_query(query="q", latency_ms=10.0, retrieved_count=6, scores=[0.5, 0.5, 0.5, 0.5, 0.1, 0.1])
    snap = m.snapshot()
    assert snap["retrieval_noise_rate"] == pytest.approx(1 / 3, abs=0.01)


def test_metrics_query_log():
    """record_query 写入 QueryLog 列表，便于审计。"""
    m = MetricsCollector()
    m.record_query(
        query="什么是 RAG", tenant_id="t1", mode="agentic",
        latency_ms=42.0, retrieved_count=4, refined_queries=["RAG 详解"],
        retrieved_chunk_ids=["c1", "c2"], user_groups=["g1"],
    )
    logs = m.query_logs()
    assert len(logs) == 1
    log = logs[0]
    assert log.tenant_id == "t1"
    assert log.mode == "agentic"
    assert log.latency_ms == 42.0
    assert log.retrieved_chunk_ids == ["c1", "c2"]
    assert log.query_id
    assert log.created_at > 0
    # as_dict 序列化
    d = log.as_dict()
    assert d["tenant_id"] == "t1"
    assert d["retrieved_chunk_ids"] == ["c1", "c2"]


def test_metrics_concurrent_safe():
    """多线程并发 record 不出错。"""
    import threading
    m = MetricsCollector()
    def worker():
        for _ in range(50):
            m.record_query(query="q", latency_ms=10.0, retrieved_count=1)
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert m.snapshot()["query_total"] == 8 * 50


def test_tracer_span_lifecycle():
    """Tracer.start_span 返回 Span，记录 name/duration/attributes。"""
    tr = Tracer()
    with tr.start_span("retrieve.hybrid") as span:
        assert isinstance(span, Span)
        assert span.name == "retrieve.hybrid"
        span.set_attribute("top_k", 10)
        time.sleep(0.005)
    assert span.duration_ms >= 5.0
    assert span.attributes["top_k"] == 10
    assert span in tr.spans


def test_tracer_nested_span_parent():
    """嵌套 span 自动建立 parent 关系。"""
    tr = Tracer()
    with tr.start_span("agent.run") as parent:
        with tr.start_span("retrieve") as child:
            pass
    assert child.parent is parent
    assert parent.parent is None


def test_tracer_export_to_dict():
    """导出所有 span 为 dict，便于审计/前端展示。"""
    tr = Tracer()
    with tr.start_span("a"):
        with tr.start_span("b"):
            pass
    data = tr.to_dict()
    assert len(data) == 2
    assert {d["name"] for d in data} == {"a", "b"}
