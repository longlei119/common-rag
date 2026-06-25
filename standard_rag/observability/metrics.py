"""可观测性指标采集。

设计文档 §4 第 136 行 + §13 监控指标：
- duplicate_rate (ingest 阶段，skipped_duplicate 占比)
- invalid_rate (ingest 阶段，chunk_count=0 且非重复 占比)
- retrieval_noise_rate (retrieve 阶段，score 低于阈值的命中占比)
- retrieve_p50_ms / retrieve_p95_ms (延迟分位)
- cache_hit_rate (语义缓存命中率，cache 模块接入后填充)
- QueryLog：所有 query 审计日志（设计文档 §9 第 186 行）

线程安全；纯内存；可被 Prometheus / server /monitor 页消费。
"""

from __future__ import annotations

import threading
import time
import uuid
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any

from standard_rag.ingest.pipeline import IngestResult


def _percentile(sorted_values: list[float], pct: float) -> float:
    """线性插值分位。"""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    # pct ∈ [0, 1]
    k = pct * (len(sorted_values) - 1)
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = k - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


@dataclass
class QueryLog:
    """单条查询审计日志（设计文档 §9）。"""
    query_id: str
    tenant_id: str
    user_groups: list[str]
    query: str
    mode: str
    steps: int
    refined_queries: list[str]
    retrieved_chunk_ids: list[str]
    latency_ms: float
    cache_hit: bool
    recall_metrics: dict[str, float]
    created_at: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "tenant_id": self.tenant_id,
            "user_groups": list(self.user_groups),
            "query": self.query,
            "mode": self.mode,
            "steps": self.steps,
            "refined_queries": list(self.refined_queries),
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
            "latency_ms": self.latency_ms,
            "cache_hit": self.cache_hit,
            "recall_metrics": dict(self.recall_metrics),
            "created_at": self.created_at,
        }


class MetricsCollector:
    """线程安全的指标采集器。

    用法：
        m = MetricsCollector()
        m.record_ingest(ingest_result)
        m.record_query(query="...", latency_ms=42.0, retrieved_count=5)
        snap = m.snapshot()  # dict[str, float | int]
    """

    def __init__(
        self,
        noise_score_threshold: float = 0.3,
        max_query_logs: int = 1000,
    ) -> None:
        self.noise_score_threshold = noise_score_threshold
        self.max_query_logs = max_query_logs

        self._lock = threading.Lock()
        # ingest 指标
        self._ingest_total = 0
        self._ingest_duplicates = 0
        self._ingest_invalid = 0
        # query 指标
        self._query_total = 0
        self._cache_hits = 0
        self._latencies: list[float] = []          # 排序的延迟列表（用 bisect 插入）
        self._noise_total_hits = 0
        self._noise_low_hits = 0
        # 审计日志
        self._logs: list[QueryLog] = []

    # ---------- ingest ----------

    def record_ingest(self, result: IngestResult) -> None:
        with self._lock:
            self._ingest_total += 1
            if getattr(result, "skipped_duplicate", False):
                self._ingest_duplicates += 1
            elif result.chunk_count == 0:
                self._ingest_invalid += 1

    # ---------- query ----------

    def record_query(
        self,
        query: str,
        latency_ms: float,
        retrieved_count: int,
        *,
        tenant_id: str = "default",
        user_groups: list[str] | None = None,
        mode: str = "auto",
        steps: int = 1,
        refined_queries: list[str] | None = None,
        retrieved_chunk_ids: list[str] | None = None,
        scores: list[float] | None = None,
        cache_hit: bool = False,
        recall_metrics: dict[str, float] | None = None,
    ) -> None:
        with self._lock:
            self._query_total += 1
            if cache_hit:
                self._cache_hits += 1
            # 延迟分位（保持有序）
            idx = bisect_left(self._latencies, latency_ms)
            self._latencies.insert(idx, latency_ms)
            # 噪声率
            if scores:
                self._noise_total_hits += len(scores)
                self._noise_low_hits += sum(1 for s in scores if s < self.noise_score_threshold)
            # 审计日志
            log = QueryLog(
                query_id=uuid.uuid4().hex,
                tenant_id=tenant_id,
                user_groups=list(user_groups or []),
                query=query,
                mode=mode,
                steps=steps,
                refined_queries=list(refined_queries or []),
                retrieved_chunk_ids=list(retrieved_chunk_ids or []),
                latency_ms=latency_ms,
                cache_hit=cache_hit,
                recall_metrics=dict(recall_metrics or {}),
                created_at=time.time(),
            )
            self._logs.append(log)
            if len(self._logs) > self.max_query_logs:
                # 丢掉最早的一半，避免无限增长
                self._logs = self._logs[-self.max_query_logs:]

    # ---------- snapshot ----------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            dup_rate = self._ingest_duplicates / self._ingest_total if self._ingest_total else 0.0
            inv_rate = self._ingest_invalid / self._ingest_total if self._ingest_total else 0.0
            cache_rate = self._cache_hits / self._query_total if self._query_total else 0.0
            noise_rate = (
                self._noise_low_hits / self._noise_total_hits
                if self._noise_total_hits else 0.0
            )
            p50 = _percentile(self._latencies, 0.50)
            p95 = _percentile(self._latencies, 0.95)
            return {
                # ingest
                "ingest_total": self._ingest_total,
                "ingest_duplicates": self._ingest_duplicates,
                "ingest_invalid": self._ingest_invalid,
                "duplicate_rate": dup_rate,
                "invalid_rate": inv_rate,
                # query
                "query_total": self._query_total,
                "cache_hits": self._cache_hits,
                "cache_hit_rate": cache_rate,
                "retrieve_p50_ms": p50,
                "retrieve_p95_ms": p95,
                "retrieval_noise_rate": noise_rate,
            }

    def query_logs(self, limit: int | None = None) -> list[QueryLog]:
        with self._lock:
            logs = list(self._logs)
        if limit is not None:
            logs = logs[-limit:]
        return logs

    def reset(self) -> None:
        with self._lock:
            self._ingest_total = 0
            self._ingest_duplicates = 0
            self._ingest_invalid = 0
            self._query_total = 0
            self._cache_hits = 0
            self._latencies.clear()
            self._noise_total_hits = 0
            self._noise_low_hits = 0
            self._logs.clear()
