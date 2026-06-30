"""配置层：pydantic-settings 驱动，支持 YAML / ENV / 显式构造。

ENV 前缀：STDRAG_，双下划分隔嵌套，如 STDRAG_EMBEDDER__PROVIDER=openai
"""

from __future__ import annotations

import io
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TenantConfig(BaseModel):
    default: str = "default"


class EmbedderConfig(BaseModel):
    provider: str = "hashing"           # hashing | bge_m3 | openai | cohere | jina
    model: str | None = None
    dim: int = 128                       # 仅 hashing 用
    device: str = "cpu"                  # cpu | cuda
    base_url: str | None = None
    api_key: SecretStr | None = None


class VectorStoreConfig(BaseModel):
    provider: str = "inmemory"           # inmemory | chroma | milvus
    uri: str | None = None               # chroma: 持久化路径；milvus: host:port
    token: str | None = None             # milvus: Zilliz Cloud token
    collection_prefix: str = "stdrag_"
    collection_name: str | None = None   # 直接指定集合名（优先于 prefix）


class KeywordStoreConfig(BaseModel):
    provider: str = "bm25"               # bm25 | elasticsearch
    k1: float = 1.5
    b: float = 0.75
    uri: str | None = None               # ES: http://localhost:9200


class RerankerConfig(BaseModel):
    provider: str | None = None          # None=不启用 | bge_reranker_v2_m3 | cohere | token_overlap
    model: str | None = None
    top_k: int = 20
    api_key: str | None = None           # cohere reranker 用


class LLMConfig(BaseModel):
    # 默认 stub：开箱即用，无需外部 LLM；生产改 openai_compat/vllm/ollama
    provider: str | None = "stub"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None


class RetrievalConfig(BaseModel):
    top_k: int = 10
    rrf_k: int = 60
    use_rrf: bool = True              # 是否使用 RRF 融合，False 则只用 dense 检索
    mmr_lambda: float = 0.5
    use_mmr: bool = False             # 默认关闭 MMR（太慢）
    candidate_multiplier: int = 4
    min_candidate_k: int = 40
    max_per_doc: int = 0

    @field_validator("mmr_lambda")
    @classmethod
    def _check_lambda(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("mmr_lambda must be in [0, 1]")
        return v


class RagasConfig(BaseModel):
    enabled: bool = False
    metrics: list[str] = Field(default_factory=lambda: [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ])
    sample_size: int = 20
    top_k: int = 5
    reference_max_chars: int = 4000
    context_max_chars: int = 2000
    judge_provider: str = "inherit_llm"
    judge_model: str | None = None
    judge_base_url: str | None = None
    judge_api_key: str | None = None
    judge_embedding_model: str | None = None


class IngestConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64
    upload_dir: str = "uploads"        # 网页上传文件的暂存目录


class AgentConfig(BaseModel):
    enabled: bool = False
    max_steps: int = 5
    conf_thresh: float = 0.8


class CacheConfig(BaseModel):
    provider: str | None = None         # memory / redis / none / None
    similarity_threshold: float = 0.95
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str | None = None


class DatabaseConfig(BaseModel):
    """数据库配置（MySQL）。"""
    provider: str = "mysql"             # mysql
    # MySQL 配置
    host: str = "127.0.0.1"
    port: int = 3306
    user: str = "root"
    password: str = "root"
    database: str = "standard_rag"


class Settings(BaseSettings):
    """顶层配置。嵌套字段用 ENV `STDRAG_<SECTION>__<FIELD>` 覆盖。"""

    model_config = SettingsConfigDict(
        env_prefix="STDRAG_",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    tenant: TenantConfig = Field(default_factory=TenantConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    keyword_store: KeywordStoreConfig = Field(default_factory=KeywordStoreConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    ragas: RagasConfig = Field(default_factory=RagasConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)

    # ---- 扁平别名（便于 ENV / 构造）----
    @property
    def top_k(self) -> int:
        return self.retrieval.top_k

    @property
    def rrf_k(self) -> int:
        return self.retrieval.rrf_k

    @property
    def mmr_lambda(self) -> float:
        return self.retrieval.mmr_lambda

    @property
    def use_mmr(self) -> bool:
        return self.retrieval.use_mmr

    # 允许 Settings(mmr_lambda=...) 透传到嵌套
    def __init__(self, **data: Any) -> None:
        # 把扁平 key 透传到 retrieval
        flat_to_retrieval = {
            "top_k", "rrf_k", "mmr_lambda", "use_mmr",
            "candidate_multiplier", "min_candidate_k", "max_per_doc",
        }
        retrieval = dict(data.get("retrieval") or {})
        for k in list(data):
            if k in flat_to_retrieval:
                retrieval[k] = data.pop(k)
        if retrieval:
            data["retrieval"] = retrieval
        super().__init__(**data)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> "Settings":
        raw = yaml.safe_load(io.StringIO(yaml_str)) or {}
        return cls(**raw)

    @classmethod
    def from_yaml_file(cls, path: str) -> "Settings":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_yaml(f.read())

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
