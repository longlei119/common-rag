"""RAGClient SDK 端到端测试。"""

from __future__ import annotations

import os
import tempfile

from standard_rag import RAGClient
from standard_rag.config import Settings


def _write_tmp(name: str, content: str) -> str:
    d = tempfile.mkdtemp()
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return p


def _client() -> RAGClient:
    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 64
    s.llm.provider = "stub"
    return RAGClient(settings=s)


def test_client_ingest_and_retrieve():
    client = _client()
    p = _write_tmp("spec.md", "# RAG\nRAG 是检索增强生成。LlamaIndex 是 RAG 框架。")
    res = client.ingest(p, tenant_id="t1", access_groups=["g1"], meta={"kb_id": "kb_1"})
    assert res.chunk_count > 0

    results = client.retrieve("什么是 RAG?", tenant_id="t1", top_k=3)
    assert len(results) > 0
    assert any("RAG" in r.chunk.content for r in results)


def test_client_answer():
    client = _client()
    p = _write_tmp("a.md", "# 概述\nRAG 检索增强生成是结合检索与生成的范式。")
    client.ingest(p, tenant_id="t1")
    ans = client.answer("什么是 RAG?", tenant_id="t1")
    assert isinstance(ans, str)
    assert len(ans) > 0


def test_client_delete():
    client = _client()
    p = _write_tmp("a.md", "# T\n内容内容内容")
    res = client.ingest(p, tenant_id="t1")
    n = client.delete_doc(res.doc_id)
    assert n > 0
    results = client.retrieve("内容", tenant_id="t1", top_k=5)
    assert all(r.chunk.doc_id != res.doc_id for r in results)


def test_client_tenant_isolation():
    client = _client()
    p1 = _write_tmp("a.md", "# T\n共享关键词 RAG 知识")
    p2 = _write_tmp("b.md", "# T\n共享关键词 RAG 知识")
    client.ingest(p1, tenant_id="t1")
    client.ingest(p2, tenant_id="t2")
    results = client.retrieve("RAG", tenant_id="t1", top_k=10)
    assert all(r.chunk.tenant_id == "t1" for r in results)


def test_client_from_yaml():
    import textwrap
    yaml = textwrap.dedent("""
    embedder:
      provider: hashing
      dim: 32
    llm:
      provider: stub
    retrieval:
      top_k: 5
    """)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "config.yaml")
    with open(p, "w", encoding="utf-8") as f:
        f.write(yaml)
    client = RAGClient.from_config_file(p)
    assert client.settings.embedder.dim == 32
    assert client.settings.top_k == 5


def test_client_unknown_provider_falls_back_to_default():
    """未知 provider 应回退到内存默认实现，不抛异常。"""
    s = Settings()
    s.embedder.provider = "unknown_xyz"
    s.llm.provider = "stub"
    client = RAGClient(settings=s)
    # 应回退到 hashing embedder
    assert client.embedder.name() == "hashing"


def test_client_answer_auto_mode():
    """SDK answer 支持 mode=auto，走 AgenticRAG 编排。"""
    client = _client()
    p = _write_tmp("a.md", "# 概述\nRAG 检索增强生成是结合检索与生成的范式。")
    client.ingest(p, tenant_id="t1")
    ans = client.answer("什么是 RAG?", tenant_id="t1", mode="auto")
    assert isinstance(ans, str)
    assert len(ans) > 0


def test_client_answer_agentic_with_trace():
    """复杂查询升级 agentic，return_trace 返回轨迹。"""
    client = _client()
    p = _write_tmp("a.md", "# 概述\nRAG 检索增强生成是结合检索与生成的范式。")
    client.ingest(p, tenant_id="t1")
    ans, result = client.answer(
        "对比 RAG 与传统检索的差异", tenant_id="t1",
        mode="auto", return_trace=True,
    )
    assert isinstance(ans, str)
    assert result.mode in {"advanced", "agentic"}
    assert len(result.trace) > 0
    # 复杂查询（含"对比""差异"）应升级 agentic
    assert result.mode == "agentic"


def test_client_answer_forced_advanced():
    client = _client()
    p = _write_tmp("a.md", "# T\nRAG 内容")
    client.ingest(p, tenant_id="t1")
    ans, result = client.answer("对比 A 与 B", tenant_id="t1", mode="advanced", return_trace=True)
    assert result.mode == "advanced"
