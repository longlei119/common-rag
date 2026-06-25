"""FastAPI 服务化封装。

路由：
  GET  /health
  POST /ingest
  POST /retrieve
  POST /answer
  DELETE /docs/{doc_id}
  GET  /admin/config         (JSON)
  GET  /admin/config.yaml
  PATCH /admin/config        (局部更新，热生效)
  GET  /                     (网页管理 UI)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from standard_rag.config import Settings
from standard_rag.sdk import RAGClient


class IngestRequest(BaseModel):
    source: str
    tenant_id: str | None = None
    access_groups: list[str] | None = None
    meta: dict | None = None


class RetrieveRequest(BaseModel):
    query: str
    tenant_id: str | None = None
    top_k: int | None = None
    kb_ids: list[str] | None = None
    user_groups: list[str] | None = None
    filters: dict | None = None


class AnswerRequest(BaseModel):
    query: str
    tenant_id: str | None = None
    top_k: int | None = None
    kb_ids: list[str] | None = None
    user_groups: list[str] | None = None
    mode: str = "auto"


def create_app(settings: Settings | None = None, client: RAGClient | None = None) -> FastAPI:
    """构造 FastAPI 应用。可传入自定义 client（测试用）。"""
    app = FastAPI(title="standard-rag", version="0.1.0")
    rag = client or RAGClient(settings=settings)
    app.state.rag = rag

    @app.get("/health")
    def health():
        return {"status": "ok", "version": "0.1.0"}

    @app.post("/ingest")
    def ingest(req: IngestRequest):
        try:
            res = rag.ingest(
                req.source, tenant_id=req.tenant_id,
                access_groups=req.access_groups, meta=req.meta,
            )
            return {
                "doc_id": res.doc_id, "source": res.source,
                "chunk_count": res.chunk_count, "tenant_id": res.tenant_id,
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/retrieve")
    def retrieve(req: RetrieveRequest):
        results = rag.retrieve(
            req.query, tenant_id=req.tenant_id, top_k=req.top_k,
            kb_ids=req.kb_ids, user_groups=req.user_groups, filters=req.filters,
        )
        return {"results": [_result_to_dict(r) for r in results]}

    @app.post("/answer")
    def answer(req: AnswerRequest):
        if rag.agentic is None:
            raise HTTPException(
                status_code=400,
                detail="LLM 未配置，无法生成答案；请在 config.llm.provider 设置（如 stub）",
            )
        ans, result = rag.answer(
            req.query, tenant_id=req.tenant_id, top_k=req.top_k,
            kb_ids=req.kb_ids, user_groups=req.user_groups,
            mode=req.mode, return_trace=True,
        )
        return {
            "answer": ans, "mode": result.mode,
            "confidence": result.confidence,
            "results": [_result_to_dict(r) for r in result.results],
            "trace": result.trace,
        }

    @app.delete("/docs/{doc_id}")
    def delete_doc(doc_id: str):
        n = rag.delete_doc(doc_id)
        return {"deleted": n}

    @app.get("/admin/config")
    def get_config():
        return rag.settings.model_dump(mode="json")

    @app.get("/admin/config.yaml", response_class=PlainTextResponse)
    def get_config_yaml():
        return rag.settings.to_yaml()

    @app.patch("/admin/config")
    def patch_config(payload: dict[str, Any]):
        """局部更新配置（热生效，但已实例化的 embedder/store 不会重建）。"""
        current = rag.settings.model_dump(mode="json")
        _deep_update(current, payload)
        rag.settings = Settings(**current)
        return rag.settings.model_dump(mode="json")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _INDEX_HTML

    return app


def _result_to_dict(r) -> dict:
    return {
        "chunk_id": r.chunk.chunk_id,
        "doc_id": r.chunk.doc_id,
        "tenant_id": r.chunk.tenant_id,
        "content": r.chunk.content,
        "score": r.score,
        "scores": r.scores,
        "section": r.chunk.section,
        "meta": r.chunk.meta,
    }


def _deep_update(target: dict, patch: dict) -> None:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_update(target[k], v)
        else:
            target[k] = v


# 极简网页管理 UI
_INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>standard-rag 管理台</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;background:#0f1320;color:#e6e9f4;margin:0;padding:24px}
h1{font-size:20px;margin:0 0 16px}
.card{background:#1a2036;border:1px solid #2a3252;border-radius:10px;padding:16px;margin-bottom:14px}
label{display:block;font-size:12px;color:#8a92ad;margin:6px 0 2px}
input,select,textarea{width:100%;background:#161b2c;border:1px solid #2a3252;color:#e6e9f4;padding:7px;border-radius:6px;font-family:inherit;font-size:13px;box-sizing:border-box}
button{background:#4f7cff;color:white;border:none;padding:8px 16px;border-radius:7px;cursor:pointer;font-size:13px;margin-right:8px}
button.ghost{background:transparent;border:1px solid #2a3252}
pre{background:#161b2c;padding:12px;border-radius:6px;overflow:auto;font-size:12px;max-height:300px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
</style>
</head>
<body>
<h1>standard-rag 管理台</h1>
<div class="card">
  <h3>配置管理</h3>
  <div class="row">
    <div>
      <label>Embedder Provider</label>
      <select id="emb-provider">
        <option value="hashing">hashing (本地测试)</option>
        <option value="bge_m3">bge_m3 (本地)</option>
        <option value="openai">openai (外网)</option>
        <option value="cohere">cohere (外网)</option>
        <option value="jina">jina (外网)</option>
      </select>
      <label>Embedder Dim (仅 hashing)</label>
      <input id="emb-dim" type="number" value="128"/>
      <label>LLM Provider</label>
      <select id="llm-provider">
        <option value="stub">stub (测试)</option>
        <option value="openai_compat">openai_compat</option>
        <option value="vllm">vllm (本地)</option>
        <option value="ollama">ollama (本地)</option>
      </select>
    </div>
    <div>
      <label>Chunk Size</label>
      <input id="chunk-size" type="number" value="512"/>
      <label>Top-K</label>
      <input id="top-k" type="number" value="10"/>
      <label>RRF k</label>
      <input id="rrf-k" type="number" value="60"/>
      <label>MMR Lambda</label>
      <input id="mmr-lambda" type="number" step="0.1" value="0.5"/>
    </div>
  </div>
  <p><button onclick="saveConfig()">保存配置</button><button class="ghost" onclick="loadConfig()">重新加载</button></p>
  <pre id="cfg-yaml">加载中...</pre>
</div>
<div class="card">
  <h3>检索调试</h3>
  <label>查询</label>
  <input id="query" placeholder="例如：什么是 RAG?"/>
  <label>租户</label>
  <input id="tenant" value="default"/>
  <label>模式</label>
  <select id="mode"><option value="auto">auto</option><option value="advanced">advanced</option><option value="agentic">agentic</option></select>
  <p style="margin-top:12px"><button onclick="retrieve()">检索</button><button onclick="answer()">问答</button></p>
  <pre id="result">-</pre>
</div>
<script>
async function loadConfig(){
  const r=await fetch('/admin/config');const c=await r.json();
  document.getElementById('emb-provider').value=c.embedder.provider;
  document.getElementById('emb-dim').value=c.embedder.dim||128;
  document.getElementById('llm-provider').value=c.llm.provider||'stub';
  document.getElementById('chunk-size').value=c.ingest.chunk_size;
  document.getElementById('top-k').value=c.retrieval.top_k;
  document.getElementById('rrf-k').value=c.retrieval.rrf_k;
  document.getElementById('mmr-lambda').value=c.retrieval.mmr_lambda;
  const y=await fetch('/admin/config.yaml');document.getElementById('cfg-yaml').textContent=await y.text();
}
async function saveConfig(){
  const payload={embedder:{provider:document.getElementById('emb-provider').value,dim:+document.getElementById('emb-dim').value},
    llm:{provider:document.getElementById('llm-provider').value},
    ingest:{chunk_size:+document.getElementById('chunk-size').value},
    retrieval:{top_k:+document.getElementById('top-k').value,rrf_k:+document.getElementById('rrf-k').value,mmr_lambda:+document.getElementById('mmr-lambda').value}};
  await fetch('/admin/config',{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  loadConfig();
}
async function retrieve(){
  const r=await fetch('/retrieve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:document.getElementById('query').value,tenant_id:document.getElementById('tenant').value})});
  document.getElementById('result').textContent=JSON.stringify(await r.json(),null,2);
}
async function answer(){
  const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:document.getElementById('query').value,tenant_id:document.getElementById('tenant').value,mode:document.getElementById('mode').value})});
  document.getElementById('result').textContent=JSON.stringify(await r.json(),null,2);
}
loadConfig();
</script>
</body>
</html>
"""
