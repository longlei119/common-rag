"""FastAPI 服务测试（用 TestClient，无需起进程）。"""

from __future__ import annotations

import os
import tempfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient

from standard_rag.config import Settings
from standard_rag.server.app import create_app


def _client():
    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 64
    s.llm.provider = "stub"
    return create_app(settings=s)


def test_health():
    client = TestClient(_client())
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_and_retrieve():
    app = _client()
    client = TestClient(app)
    # 灌库
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write("# RAG\nRAG 是检索增强生成。")
        path = f.name
    r = client.post("/ingest", json={
        "source": path, "tenant_id": "t1", "access_groups": ["g1"],
        "meta": {"kb_id": "kb_1"},
    })
    assert r.status_code == 200
    assert r.json()["chunk_count"] > 0

    r = client.post("/retrieve", json={
        "query": "什么是 RAG", "tenant_id": "t1", "top_k": 5,
    })
    assert r.status_code == 200
    data = r.json()
    assert len(data["results"]) > 0
    assert "RAG" in data["results"][0]["content"]


def test_retrieve_request_can_disable_mmr():
    app = _client()
    client = TestClient(app)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write("# RAG\nRAG 是检索增强生成。")
        path = f.name
    client.post("/ingest", json={"source": path, "tenant_id": "t1"})

    seen: list[bool | None] = []
    original = app.state.rag.retriever.retrieve

    def wrapped(query):
        seen.append(query.use_mmr)
        return original(query)

    app.state.rag.retriever.retrieve = wrapped
    r = client.post("/retrieve", json={
        "query": "什么是 RAG", "tenant_id": "t1", "top_k": 5, "use_mmr": False,
    })

    assert r.status_code == 200
    assert seen == [False]


def test_answer():
    app = _client()
    client = TestClient(app)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write("# 概述\nRAG 检索增强生成是结合检索与生成的范式。")
        path = f.name
    client.post("/ingest", json={"source": path, "tenant_id": "t1"})
    r = client.post("/answer", json={
        "query": "什么是 RAG?", "tenant_id": "t1", "mode": "auto",
    })
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert len(data["answer"]) > 0
    assert data["mode"] in {"advanced", "agentic"}


def test_answer_llm_not_configured_returns_400():
    """LLM 未配置时 /answer 应返回 400 友好错误，而非 500。"""
    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 64
    s.llm.provider = None  # 显式禁用 LLM
    app = create_app(settings=s)
    client = TestClient(app)
    r = client.post("/answer", json={"query": "x", "tenant_id": "t1"})
    assert r.status_code == 400
    assert "LLM" in r.json()["detail"]


def test_admin_config_get_and_update():
    app = _client()
    client = TestClient(app)
    r = client.get("/admin/config")
    assert r.status_code == 200
    cfg = r.json()
    assert "embedder" in cfg
    # 更新 embedder provider
    r = client.patch("/admin/config", json={
        "embedder": {"provider": "hashing", "dim": 128},
    })
    assert r.status_code == 200
    assert r.json()["embedder"]["dim"] == 128


def test_admin_config_to_yaml():
    app = _client()
    client = TestClient(app)
    r = client.get("/admin/config.yaml")
    assert r.status_code == 200
    assert "embedder" in r.text


def test_docs_list_and_detail():
    """文档列表与分块详情路由。"""
    app = _client()
    client = TestClient(app)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write("# RAG\n检索增强生成。\n\n## 架构\n基于 LlamaIndex。")
        path = f.name
    client.post("/ingest", json={"source": path, "tenant_id": "t1"})

    r = client.get("/docs")
    assert r.status_code == 200
    docs = r.json()["docs"]
    assert len(docs) >= 1
    doc_id = docs[0]["doc_id"]
    assert docs[0]["chunk_count"] > 0

    r = client.get(f"/docs/{doc_id}")
    assert r.status_code == 200
    detail = r.json()
    assert detail["doc_id"] == doc_id
    assert len(detail["chunks"]) == docs[0]["chunk_count"]
    assert "content" in detail["chunks"][0]

    r = client.get("/docs/nonexistent")
    assert r.status_code == 404


def test_admin_eval():
    """/admin/eval 跑 mini benchmark。"""
    app = _client()
    client = TestClient(app)
    r = client.post("/admin/eval?benchmark=mini&top_k=10")
    assert r.status_code == 200
    d = r.json()
    assert d["num_samples"] == 5
    assert "recall_at_5" in d
    assert "ndcg_at_10" in d
    assert len(d["per_sample"]) == 5


def test_eval_helpers_use_dureader_5k_tenant_and_reject_empty_hits():
    from fastapi import HTTPException
    from standard_rag.server.routes import (
        _default_eval_tenant,
        _raise_if_no_eval_samples,
        _raise_if_eval_returned_no_hits,
    )

    assert _default_eval_tenant("dureader_5k") == "dureader_5k"
    assert _default_eval_tenant("mini") == "eval_mini"

    class Rag:
        vector_store = type("VS", (), {"collection_name": "dureader_5k"})()

    with pytest.raises(HTTPException) as exc:
        _raise_if_eval_returned_no_hits(
            benchmark="dureader_5k",
            tenant_id="dureader_5k",
            result={"per_sample": [{"hit_doc_ids": []}]},
            rag=Rag(),
        )
    assert exc.value.status_code == 400
    assert "dureader_5k" in exc.value.detail

    with pytest.raises(HTTPException) as exc:
        _raise_if_no_eval_samples(
            benchmark="dureader_5k",
            queries={},
            qrels={},
        )
    assert exc.value.status_code == 400
    assert "queries=0" in exc.value.detail


def test_upload_and_ingest(tmp_path):
    """/upload 接收文件后 /ingest 能灌库。"""
    s = Settings()
    s.embedder.provider = "hashing"
    s.embedder.dim = 64
    s.llm.provider = "stub"
    s.ingest.upload_dir = str(tmp_path / "uploads")
    app = create_app(settings=s)
    client = TestClient(app)

    content = "# 测试\n上传文件后入库。"
    r = client.post(
        "/upload",
        files={"file": ("upload_test.md", content.encode("utf-8"), "text/markdown")},
    )
    assert r.status_code == 200
    up = r.json()
    assert up["filename"] == "upload_test.md"
    assert up["size"] > 0
    assert up["source"].endswith("upload_test.md")

    r = client.post("/ingest", json={"source": up["source"], "tenant_id": "t1"})
    assert r.status_code == 200
    ing = r.json()
    assert ing["chunk_count"] > 0
    assert ing["tenant_id"] == "t1"

    r = client.get(f"/docs/{ing['doc_id']}/file")
    assert r.status_code == 200
    assert "上传文件后入库" in r.text


def test_static_index_html_exists():
    """拆分后 static/index.html 物理文件存在，且 / 路由读取它。"""
    from pathlib import Path
    from standard_rag.server import app as app_module
    static_path = Path(app_module.__file__).parent / "static" / "index.html"
    assert static_path.exists()
    html = static_path.read_text(encoding="utf-8")
    assert "<!doctype html>" in html.lower()
    assert "page-monitor" in html  # 六页布局标识
    assert "function fmtNumber" in html
    assert "await readError(r)" in html
    assert "data.confidence.toFixed" not in html
    assert "if (hash === 'retrieve') loadRuntimeDefaults()" in html
    assert "$('ret-tenant').value = c.tenant.default || 'default'" in html
    assert 'id="ret-use-mmr"' in html
    assert "MMR 慢速去冗余" in html
    assert "$('ret-use-mmr').checked = false" in html
    assert "use_mmr: $('ret-use-mmr').checked" in html
    assert "function docFileUrl" in html
    assert "function importFileUrl" in html
    assert "target=\"_blank\" rel=\"noopener\"" in html
    assert 'id="ragas-judge-provider"' in html
    assert 'id="ragas-judge-embedding-model"' in html
    assert "payload.ragas" in html


def test_routes_and_admin_modules_importable():
    """routes.py 与 admin.py 独立模块可导入，且注册路由函数存在。"""
    from standard_rag.server import routes, admin
    assert callable(routes.register_routes)
    assert callable(admin.register_admin)
