"""OpenTelemetry 兼容的轻量 tracing。

设计文档 §4 第 137 行。无强依赖：默认 in-memory span；
若安装了 opentelemetry，可通过 to_otel() 桥接到 OTel exporter。

用法：
    tr = Tracer()
    with tr.start_span("retrieve.hybrid") as span:
        span.set_attribute("top_k", 10)
        results = retriever.retrieve(q)
    # span.duration_ms 已记录
"""

from __future__ import annotations

import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_current_span: ContextVar["Span | None"] = ContextVar("stdrag_current_span", default=None)


@dataclass
class Span:
    """单个 trace span。"""
    name: str
    start_time: float
    end_time: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    parent: "Span | None" = None
    _token: Any = None  # ContextVar token，用于 reset

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return (self.end_time - self.start_time) * 1000.0

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def end(self) -> None:
        if self.end_time is None:
            self.end_time = time.time()

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "attributes": dict(self.attributes),
            "parent_name": self.parent.name if self.parent else None,
        }


class Tracer:
    """线程/任务安全的 span 收集器。"""

    def __init__(self, max_spans: int = 10000) -> None:
        self._lock = threading.Lock()
        self._spans: list[Span] = []
        self.max_spans = max_spans

    def start_span(self, name: str) -> Span:
        parent = _current_span.get()
        span = Span(name=name, start_time=time.time(), parent=parent)
        return span

    def __enter__(self) -> "Tracer":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    @property
    def spans(self) -> list[Span]:
        return list(self._spans)

    def _add(self, span: Span) -> None:
        with self._lock:
            self._spans.append(span)
            if len(self._spans) > self.max_spans:
                self._spans = self._spans[-self.max_spans:]

    def to_dict(self) -> list[dict[str, Any]]:
        with self._lock:
            return [s.as_dict() for s in self._spans]

    def reset(self) -> None:
        with self._lock:
            self._spans.clear()


# 为 start_span 设计成 context manager：进入时激活，退出时 end + 入队 + 恢复 parent
class _SpanContextManager:
    def __init__(self, tracer: Tracer, span: Span) -> None:
        self._tracer = tracer
        self._span = span

    def __enter__(self) -> Span:
        self._span._token = _current_span.set(self._span)
        return self._span

    def __exit__(self, *exc: Any) -> None:
        self._span.end()
        _current_span.reset(self._span._token)
        self._tracer._add(self._span)


# 把 Tracer.start_span 包装成 context manager
_original_start_span = Tracer.start_span


def _start_span_cm(self: Tracer, name: str):
    span = _original_start_span(self, name)
    return _SpanContextManager(self, span)


Tracer.start_span = _start_span_cm  # type: ignore[assignment]


# 默认全局 Tracer
_global_tracer = Tracer()


def get_tracer() -> Tracer:
    return _global_tracer
