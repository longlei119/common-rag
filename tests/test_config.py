"""配置层测试。"""

from __future__ import annotations

import textwrap

from standard_rag.config import Settings


def test_settings_from_yaml():
    yaml = textwrap.dedent("""
    tenant:
      default: t1
    embedder:
      provider: hashing
      dim: 64
    vector_store:
      provider: inmemory
    keyword_store:
      provider: bm25
      k1: 1.5
      b: 0.75
    retrieval:
      top_k: 5
      rrf_k: 60
      mmr_lambda: 0.5
      use_mmr: true
      min_candidate_k: 25
      max_per_doc: 2
    ingest:
      chunk_size: 256
      chunk_overlap: 32
    """)
    s = Settings.from_yaml(yaml)
    assert s.tenant.default == "t1"
    assert s.embedder.provider == "hashing"
    assert s.embedder.dim == 64
    assert s.vector_store.provider == "inmemory"
    assert s.keyword_store.k1 == 1.5
    assert s.retrieval.top_k == 5
    assert s.retrieval.min_candidate_k == 25
    assert s.retrieval.max_per_doc == 2
    assert s.ingest.chunk_size == 256


def test_settings_defaults():
    s = Settings()
    assert s.embedder.provider == "hashing"
    assert s.vector_store.provider == "inmemory"
    assert s.keyword_store.provider == "bm25"
    assert s.retrieval.top_k == 10
    assert s.retrieval.min_candidate_k == 40
    assert s.retrieval.max_per_doc == 0
    assert s.ingest.chunk_size == 512


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("STDRAG_EMBEDDER__PROVIDER", "openai")
    monkeypatch.setenv("STDRAG_EMBEDDER__API_KEY", "sk-xxx")
    s = Settings()
    assert s.embedder.provider == "openai"
    assert s.embedder.api_key.get_secret_value() == "sk-xxx"


def test_settings_validation_rejects_invalid_mmr_lambda():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Settings(mmr_lambda=1.5)  # type: ignore[arg-type]


def test_settings_to_yaml_roundtrip():
    s = Settings(mmr_lambda=0.3, top_k=8)
    yaml = s.to_yaml()
    s2 = Settings.from_yaml(yaml)
    assert s2.mmr_lambda == 0.3
    assert s2.top_k == 8
