"""observability 子包：metrics 采集 + tracing。

设计文档 §4 第 135-137 行。
- metrics.py：duplicate_rate / invalid_rate / retrieval_noise_rate / P95 / cache_hit_rate + QueryLog
- tracing.py：OpenTelemetry 兼容的轻量 span（无强依赖；可选 OTel exporter）
"""

from standard_rag.observability.metrics import MetricsCollector, QueryLog
from standard_rag.observability.tracing import Span, Tracer, get_tracer

__all__ = [
    "MetricsCollector",
    "QueryLog",
    "Span",
    "Tracer",
    "get_tracer",
]
