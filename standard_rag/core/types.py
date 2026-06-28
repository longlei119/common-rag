"""核心数据类型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """入库前的原始文档。"""

    doc_id: str
    source: str                       # 文件路径或 URL
    mime: str                         # text/markdown, application/pdf, ...
    content: str                      # 抽取后的纯文本（含表格的文本表示）
    meta: dict[str, Any] = field(default_factory=dict)
    tenant_id: str = "default"
    access_groups: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """切分后的检索单元。"""

    chunk_id: str
    doc_id: str
    tenant_id: str
    content: str
    tokens: int = 0
    parent_chunk_id: str | None = None
    section: str | None = None        # 章节路径，如 "第一节 / 经营情况"
    meta: dict[str, Any] = field(default_factory=dict)
    access_groups: list[str] = field(default_factory=list)
    is_table: bool = False


@dataclass
class Query:
    """检索请求。"""

    query: str
    tenant_id: str = "default"
    top_k: int = 10
    filters: dict[str, Any] = field(default_factory=dict)
    user_groups: list[str] = field(default_factory=list)
    mode: str = "auto"                # auto | advanced | agentic
    kb_ids: list[str] = field(default_factory=list)
    use_mmr: bool | None = None       # None 表示使用全局配置；True/False 表示请求级覆盖
    use_cache: bool | None = None     # None 表示使用全局配置；True/False 表示请求级覆盖


@dataclass
class RetrievalResult:
    """单条检索结果。"""

    chunk: Chunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)   # bm25/dense/rerank


@dataclass
class TraceStep:
    """单个执行步骤的追踪信息。"""

    step: str                          # 步骤名称：embedding / bm25 / dense / rrf / rerank / mmr / cache
    latency_ms: float = 0.0            # 耗时（毫秒）
    params: dict = field(default_factory=dict)  # 参数：model, dim, top_k, rrf_k, lambda 等
    input_count: int = 0               # 输入数量
    output_count: int = 0              # 输出数量
    details: dict = field(default_factory=dict)  # 其他详情：top_scores, cache_hit 等


@dataclass
class TraceInfo:
    """完整执行轨迹。"""

    steps: list[TraceStep] = field(default_factory=list)
    total_latency_ms: float = 0.0
    cache_hit: bool = False
