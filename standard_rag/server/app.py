"""FastAPI 服务化封装。

路由：
  GET    /health
  POST   /upload                     (multipart 文件上传，返回 source 路径)
  POST   /ingest
  POST   /retrieve
  POST   /answer
  GET    /docs                        (文档列表)
  GET    /docs/{doc_id}               (文档元信息 + 分块)
  DELETE /docs/{doc_id}
  GET    /admin/config                (JSON)
  GET    /admin/config.yaml
  PATCH  /admin/config                (局部更新，热生效)
  POST   /admin/eval                  (跑 mini benchmark)
  GET    /                            (网页管理 UI)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from standard_rag.config import Settings
from standard_rag.core.types import Document
from standard_rag.evaluate.benchmarks import build_benchmark
from standard_rag.evaluate.benchmarks.mini import MiniBenchmark
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.evaluate.runner import EvalRunner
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
    app = FastAPI(
        title="standard-rag", version="0.1.0",
        docs_url=None, redoc_url=None, openapi_url="/admin/openapi.json",
    )
    rag = client or RAGClient(settings=settings)
    app.state.rag = rag

    @app.get("/health")
    def health():
        return {"status": "ok", "version": "0.1.0"}

    @app.post("/upload")
    async def upload(file: UploadFile = File(...)):
        """接收网页上传的文件，保存到 upload_dir，返回 source 路径供 /ingest 使用。"""
        upload_dir = Path(rag.settings.ingest.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        # 防路径穿越：只用文件名
        safe_name = Path(file.filename).name
        if not safe_name:
            raise HTTPException(status_code=400, detail="文件名非法")
        dest = upload_dir / safe_name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        return {
            "source": str(dest.resolve()),
            "filename": safe_name,
            "size": dest.stat().st_size,
        }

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

    @app.get("/docs")
    def list_docs(tenant_id: str | None = None):
        """列出所有文档（按 doc_id 聚合 chunks）。"""
        chunks = _all_chunks(rag)
        docs: dict[str, dict] = {}
        for c in chunks:
            if tenant_id and c.tenant_id != tenant_id:
                continue
            d = docs.setdefault(c.doc_id, {
                "doc_id": c.doc_id, "tenant_id": c.tenant_id,
                "chunk_count": 0, "section": c.section,
                "access_groups": c.access_groups, "meta": c.meta,
                "source": c.meta.get("source", c.doc_id),
            })
            d["chunk_count"] += 1
        return {"docs": list(docs.values())}

    @app.get("/docs/{doc_id}")
    def get_doc(doc_id: str):
        """文档详情：元信息 + 所有 chunks。"""
        chunks = [c for c in _all_chunks(rag) if c.doc_id == doc_id]
        if not chunks:
            raise HTTPException(status_code=404, detail=f"doc_id={doc_id} 不存在")
        return {
            "doc_id": doc_id,
            "tenant_id": chunks[0].tenant_id,
            "chunk_count": len(chunks),
            "access_groups": chunks[0].access_groups,
            "meta": chunks[0].meta,
            "source": chunks[0].meta.get("source", doc_id),
            "chunks": [_chunk_to_dict(c) for c in chunks],
        }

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

    @app.post("/admin/eval")
    def run_eval(benchmark: str = "mini", top_k: int = 10):
        """跑 benchmark 评估，返回指标报告。支持 mini / mteb_zh / dureader / beir。"""
        bm = build_benchmark(benchmark)
        if bm is None:
            raise HTTPException(
                status_code=400,
                detail=f"未知 benchmark '{benchmark}'；支持：mini / mteb_zh / dureader",
            )
        try:
            corpus, queries, qrels = bm.load()
        except NotImplementedError as e:
            raise HTTPException(status_code=404, detail=str(e))
        # 灌库到 eval 租户（先清同 doc_id 旧数据）
        for doc_id, text in corpus.items():
            rag.ingest_pipeline.ingest_document(Document(
                doc_id=doc_id, source=f"{benchmark}://{doc_id}", mime="text/plain",
                content=text, tenant_id="eval",
            ))
        samples = [
            GoldenSample(query_id=qid, query=q, positive_doc_ids=qrels[qid])
            for qid, q in queries.items()
            if qrels.get(qid)
        ]
        runner = EvalRunner(
            retriever=rag.retriever, samples=samples,
            top_k=top_k, tenant_id="eval",
        )
        report = runner.run()
        return report.to_dict()

    @app.get("/metrics")
    def metrics():
        """监控指标快照（duplicate_rate / invalid_rate / noise_rate / P95 / cache_hit）。"""
        return rag.metrics.snapshot()

    @app.get("/query_logs")
    def query_logs(limit: int = 100):
        """查询审计日志（最近 limit 条）。"""
        logs = rag.metrics.query_logs(limit=limit)
        return {"logs": [log.as_dict() for log in logs]}

    @app.get("/admin/traces")
    def traces():
        """最近的 trace spans。"""
        return {"spans": rag.tracer.to_dict()}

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


def _chunk_to_dict(c) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "tenant_id": c.tenant_id,
        "content": c.content,
        "tokens": c.tokens,
        "parent_chunk_id": c.parent_chunk_id,
        "section": c.section,
        "meta": c.meta,
        "access_groups": c.access_groups,
        "is_table": c.is_table,
    }


def _all_chunks(rag: RAGClient) -> list:
    """从 vector_store 内部聚合所有 chunks（兼容 InMemoryVectorStore）。"""
    store = rag.vector_store
    chunks = getattr(store, "_chunks", None)
    if chunks is None:
        return []
    return list(chunks.values())


def _deep_update(target: dict, patch: dict) -> None:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_update(target[k], v)
        else:
            target[k] = v


# 网页管理 UI（六页布局，对齐 prototype）
_INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>standard-rag 管理台</title>
<style>
:root{--bg:#0f1320;--bg-2:#161b2c;--card:#1a2036;--card-2:#20284a;--border:#2a3252;--text:#e6e9f4;--muted:#8a92ad;--primary:#4f7cff;--primary-2:#6b94ff;--good:#2ecc71;--warn:#f5a623;--bad:#e74c3c;--tag-ok-bg:rgba(46,204,113,.15);--tag-warn-bg:rgba(245,166,35,.15);--tag-run-bg:rgba(79,124,255,.15)}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100%}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;font-size:14px;display:flex;min-height:100vh}
.sidebar{width:240px;flex-shrink:0;background:var(--bg-2);border-right:1px solid var(--border);padding:20px 0;display:flex;flex-direction:column}
.brand{display:flex;align-items:center;gap:10px;padding:0 20px 20px;border-bottom:1px solid var(--border)}
.logo{width:36px;height:36px;border-radius:8px;background:linear-gradient(135deg,var(--primary),#8a5cff);display:flex;align-items:center;justify-content:center;font-weight:700;color:white}
.brand-title{font-weight:600;font-size:15px}
.brand-sub{font-size:11px;color:var(--muted);margin-top:2px}
.menu{flex:1;padding:16px 12px;display:flex;flex-direction:column;gap:4px}
.menu-item{display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:8px;color:var(--muted);text-decoration:none;font-size:13px;transition:all .15s}
.menu-item:hover{background:var(--card);color:var(--text)}
.menu-item.active{background:var(--primary);color:white}
.menu-item .mi{width:18px;display:inline-block;text-align:center;font-size:13px}
.side-foot{padding:16px 20px;border-top:1px solid var(--border)}
.tenant-box,.mode-box{margin-bottom:10px}
.side-foot .label{font-size:11px;color:var(--muted)}
.side-foot .value{font-size:13px;font-weight:500;margin-top:2px}
.main{flex:1;padding:28px 36px;overflow-y:auto}
.page{display:none}
.page.active{display:block}
.page-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:24px}
.page-head h1{font-size:22px;margin:0;font-weight:600}
.actions{display:flex;gap:8px}
.btn{padding:7px 16px;border-radius:7px;border:1px solid var(--border);background:var(--card);color:var(--text);font-size:13px;cursor:pointer;transition:all .15s}
.btn:hover{background:var(--card-2)}
.btn.primary{background:var(--primary);border-color:var(--primary);color:white}
.btn.primary:hover{background:var(--primary-2)}
.btn.ghost{background:transparent}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin-bottom:20px}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.kpi-label{font-size:12px;color:var(--muted)}
.kpi-value{font-size:22px;font-weight:600;margin:6px 0 4px}
.kpi-value.good{color:var(--good)}
.kpi-value.warn{color:var(--warn)}
.kpi-foot{font-size:11px;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin-bottom:16px}
.card-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.card-head h3{margin:0;font-size:14px;font-weight:600}
.hint{font-size:11px;color:var(--muted)}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid-debug{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.table{width:100%;border-collapse:collapse;font-size:13px}
.table th,.table td{padding:10px 8px;text-align:left;border-bottom:1px solid var(--border)}
.table th{color:var(--muted);font-weight:500;font-size:12px}
.table.small th,.table.small td{padding:7px 6px;font-size:12px}
.muted{color:var(--muted)}
.small{font-size:12px}
.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:500}
.tag.ok{background:var(--tag-ok-bg);color:var(--good)}
.tag.warn{background:var(--tag-warn-bg);color:var(--warn)}
.tag.run{background:var(--tag-run-bg);color:var(--primary-2)}
.form-row{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.form-row label{font-size:12px;color:var(--muted);min-width:70px}
.form-row input,.form-row select{background:var(--bg-2);border:1px solid var(--border);color:var(--text);padding:6px 10px;border-radius:6px;font-size:13px;font-family:inherit;min-width:160px;flex:1}
.form-row input:disabled{opacity:.5}
.check{display:inline-flex;align-items:center;gap:5px;min-width:auto!important;color:var(--text)!important}
.check input{min-width:auto!important;width:auto!important;flex:none!important}
.recent-q{list-style:none;padding:0;margin:0}
.recent-q li{padding:10px 0;border-bottom:1px solid var(--border)}
.recent-q li:last-child{border-bottom:none}
.q-text{font-size:13px}
.q-meta{font-size:11px;color:var(--muted);margin-top:3px}
.dropzone{border:2px dashed var(--border);border-radius:10px;padding:30px 20px;text-align:center;margin-bottom:16px;background:var(--bg-2);cursor:pointer}
.dropzone:hover{border-color:var(--primary)}
.dz-icon{font-size:28px;color:var(--primary);margin-bottom:6px}
.dz-text{font-size:14px;margin-bottom:4px}
.dz-sub{font-size:12px;color:var(--muted)}
.pipeline{list-style:none;padding:0;margin:0}
.pipeline li{padding:10px 12px 10px 36px;position:relative;border-left:2px solid var(--border);margin-left:12px;font-size:13px}
.pipeline li::before{content:"";position:absolute;left:-7px;top:14px;width:12px;height:12px;border-radius:50%;background:var(--border)}
.pipeline li.done{color:var(--text)}
.pipeline li.done::before{background:var(--good)}
.pipeline li.run{color:var(--primary-2)}
.pipeline li.run::before{background:var(--primary);animation:pulse 1.4s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.step-meta{font-size:11px;color:var(--muted);margin-left:6px}
.bar{width:100px;height:6px;background:var(--bg-2);border-radius:3px;overflow:hidden;display:inline-block;vertical-align:middle}
.bar span{display:block;height:100%;background:var(--primary)}
.link{color:var(--primary-2);cursor:pointer;text-decoration:none;font-size:12px;background:none;border:none;padding:0;font-family:inherit}
.link:hover{text-decoration:underline}
.search-box{display:flex;gap:10px;align-items:center;margin-bottom:12px}
.search-input{flex:1;background:var(--bg-2);border:1px solid var(--border);color:var(--text);padding:10px 14px;border-radius:8px;font-size:14px;font-family:inherit}
.search-mode{background:var(--bg-2);border:1px solid var(--border);color:var(--text);padding:10px 12px;border-radius:8px;font-size:13px;min-width:110px}
.trace{list-style:none;padding:0;margin:0}
.trace li{padding:10px 0;border-bottom:1px solid var(--border);display:flex;gap:12px}
.trace li:last-child{border-bottom:none}
.trace-step{font-weight:600;color:var(--primary-2);font-size:12px;min-width:130px}
.trace-body{font-size:13px;color:var(--text);flex:1}
.chunks{list-style:none;padding:0;margin:0}
.chunks li{padding:10px 0;border-bottom:1px solid var(--border)}
.chunks li:last-child{border-bottom:none}
.ch-head{display:flex;align-items:center;gap:8px;margin-bottom:4px;flex-wrap:wrap}
.ch-rank{width:20px;height:20px;background:var(--primary);color:white;border-radius:4px;font-size:11px;display:flex;align-items:center;justify-content:center;font-weight:600}
.ch-score{font-weight:600;color:var(--good);font-size:12px}
.ch-src{font-size:11px;color:var(--muted);margin-left:auto}
.ch-body{font-size:13px;line-height:1.5}
.ch-meta{font-size:11px;color:var(--muted);margin-top:3px}
.answer{background:var(--bg-2);border-left:3px solid var(--primary);padding:14px 16px;border-radius:6px;font-size:13px;line-height:1.7;white-space:pre-wrap}
.chart{display:flex;flex-direction:column;gap:10px}
.chart-row{display:flex;align-items:center;gap:10px}
.chart-label{width:160px;font-size:13px}
.chart-bar{flex:1;background:var(--bg-2);border-radius:4px;height:18px;overflow:hidden}
.chart-bar span{display:block;height:100%;background:linear-gradient(90deg,var(--primary),var(--primary-2))}
.chart-val{width:40px;font-size:12px;color:var(--muted)}
.spark{width:100%}
.spark svg{width:100%;height:120px;display:block}
.toast{position:fixed;bottom:24px;right:24px;background:var(--card);border:1px solid var(--border);border-left:3px solid var(--good);padding:12px 18px;border-radius:8px;font-size:13px;z-index:200;box-shadow:0 8px 24px rgba(0,0,0,.4);display:none}
.toast.show{display:block}
.toast.warn{border-left-color:var(--warn)}
.toast.bad{border-left-color:var(--bad)}
.drawer{position:fixed;inset:0;z-index:100;display:none}
.drawer.open{display:block}
.drawer-mask{position:absolute;inset:0;background:rgba(0,0,0,.5)}
.drawer-panel{position:absolute;top:0;right:0;bottom:0;width:min(640px,90vw);background:var(--bg-2);border-left:1px solid var(--border);display:flex;flex-direction:column}
.drawer-head{padding:18px 22px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center}
.drawer-head h2{margin:0;font-size:16px;font-weight:600}
.dd-sub{font-size:12px;color:var(--muted);margin-top:4px}
.drawer-body{flex:1;overflow-y:auto;padding:18px 22px}
.dd-meta{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin-bottom:14px;display:grid;grid-template-columns:1fr 1fr;gap:6px 18px;font-size:12px}
.dd-meta-row{display:flex;gap:8px}
.dd-k{color:var(--muted);min-width:110px}
.dd-v{color:var(--text)}
.dd-v.mono{font-family:ui-monospace,"SF Mono",Consolas,monospace;font-size:11px}
.dd-toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.dd-filter{flex:1;min-width:200px;background:var(--card);border:1px solid var(--border);color:var(--text);padding:7px 10px;border-radius:6px;font-size:13px;font-family:inherit}
.dd-sort{background:var(--card);border:1px solid var(--border);color:var(--text);padding:7px 10px;border-radius:6px;font-size:13px}
.dd-stats{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:var(--muted);padding:8px 0 12px;border-bottom:1px solid var(--border);margin-bottom:10px}
.dd-stats b{color:var(--text);font-weight:600;margin-left:4px}
.dd-chunks{display:flex;flex-direction:column;gap:8px}
.dd-chunk{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.dd-chunk.parent{border-left:3px solid var(--primary)}
.dd-chunk.child{margin-left:18px;border-left:3px solid var(--border)}
.dd-ch-head{display:flex;align-items:center;gap:8px;font-size:11px;color:var(--muted);margin-bottom:5px;flex-wrap:wrap}
.dd-ch-id{font-family:ui-monospace,Consolas,monospace;color:var(--primary-2)}
.dd-ch-tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:10px;background:var(--tag-run-bg);color:var(--primary-2)}
.dd-ch-tag.parent-tag{background:var(--tag-ok-bg);color:var(--good)}
.dd-ch-section{color:var(--muted)}
.dd-ch-tokens{margin-left:auto}
.dd-ch-body{font-size:12.5px;line-height:1.55;color:var(--text);white-space:pre-wrap;word-break:break-word;max-height:160px;overflow:hidden}
.dd-chunk.collapsed .dd-ch-body{max-height:0;margin:0}
.dd-ch-expand{font-size:11px;color:var(--primary-2);cursor:pointer;margin-top:4px;display:inline-block}
.dd-empty{color:var(--muted);font-size:13px;padding:30px 0;text-align:center}
.empty{color:var(--muted);font-size:13px;padding:20px 0;text-align:center}
</style>
</head>
<body>
<aside class="sidebar">
  <div class="brand">
    <div class="logo">SR</div>
    <div class="brand-text">
      <div class="brand-title">standard-rag</div>
      <div class="brand-sub">可复用 RAG 内核 · v0.1</div>
    </div>
  </div>
  <nav class="menu">
    <a class="menu-item active" data-page="dashboard" href="#dashboard"><span class="mi">◎</span>总览</a>
    <a class="menu-item" data-page="config" href="#config"><span class="mi">⚙</span>配置管理</a>
    <a class="menu-item" data-page="ingest" href="#ingest"><span class="mi">⬆</span>文档入库</a>
    <a class="menu-item" data-page="retrieve" href="#retrieve"><span class="mi">⌕</span>检索调试</a>
    <a class="menu-item" data-page="evaluate" href="#evaluate"><span class="mi">✓</span>评估中心</a>
    <a class="menu-item" data-page="monitor" href="#monitor"><span class="mi">▮</span>监控</a>
  </nav>
  <div class="side-foot">
    <div class="tenant-box"><div class="label">当前租户</div><div class="value" id="side-tenant">default</div></div>
    <div class="mode-box"><div class="label">RAG 模式</div><div class="value">auto (Adaptive)</div></div>
  </div>
</aside>

<main class="main">
  <!-- 总览 -->
  <section class="page active" id="page-dashboard">
    <header class="page-head">
      <h1>总览</h1>
      <div class="actions"><button class="btn primary" onclick="goto('ingest')">开始入库</button></div>
    </header>
    <div class="kpi-row" id="dash-kpis"></div>
    <div class="grid-2">
      <div class="card">
        <div class="card-head"><h3>最近入库</h3><button class="link" onclick="goto('ingest')">查看全部 →</button></div>
        <table class="table">
          <thead><tr><th>文档</th><th>租户</th><th>Chunks</th><th>操作</th></tr></thead>
          <tbody id="dash-docs"><tr><td colspan="4" class="empty">加载中...</td></tr></tbody>
        </table>
      </div>
      <div class="card">
        <div class="card-head"><h3>最近查询</h3><button class="link" onclick="goto('retrieve')">检索调试 →</button></div>
        <ul class="recent-q" id="dash-queries"><li class="empty">暂无查询记录</li></ul>
      </div>
    </div>
  </section>

  <!-- 配置管理 -->
  <section class="page" id="page-config">
    <header class="page-head">
      <h1>配置管理</h1>
      <div class="actions"><button class="btn ghost" onclick="exportYaml()">导出 YAML</button><button class="btn primary" onclick="saveConfig()">保存配置</button></div>
    </header>
    <div class="card">
      <div class="card-head"><h3>Embedding 模型</h3><span class="hint">默认本地 hashing（零依赖），可切换外网</span></div>
      <div class="form-row">
        <label>Provider</label>
        <select id="emb-provider">
          <optgroup label="本地（默认）">
            <option value="hashing">hashing（测试用，零下载）</option>
            <option value="bge_m3">BGE-M3（中英混合）</option>
          </optgroup>
          <optgroup label="外网 API">
            <option value="openai">OpenAI text-embedding-3</option>
            <option value="cohere">Cohere embed-v3</option>
            <option value="jina">Jina embeddings-v3</option>
          </optgroup>
        </select>
      </div>
      <div class="form-row"><label>模型</label><input id="emb-model" placeholder="如 BAAI/bge-m3"/></div>
      <div class="form-row"><label>Dim (仅 hashing)</label><input id="emb-dim" type="number" value="128"/><label>设备</label><select id="emb-device"><option value="cpu">cpu</option><option value="cuda">cuda</option></select></div>
      <div class="form-row"><label>Base URL</label><input id="emb-base-url" placeholder="外网 provider 时启用"/><label>API Key</label><input id="emb-api-key" type="password" placeholder="外网 provider 时启用"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>向量库</h3></div>
      <div class="form-row"><label>Provider</label><select id="vs-provider"><option value="inmemory">InMemory（测试）</option><option value="chroma">Chroma</option><option value="milvus">Milvus</option></select><label>URI</label><input id="vs-uri" placeholder="http://127.0.0.1:19530"/></div>
      <div class="form-row"><label>Collection 前缀</label><input id="vs-prefix" value="stdrag_"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>关键词检索</h3></div>
      <div class="form-row"><label>Provider</label><select id="kw-provider"><option value="bm25">BM25（内存）</option><option value="elasticsearch">Elasticsearch</option></select><label>k1</label><input id="kw-k1" type="number" step="0.1" value="1.5"/><label>b</label><input id="kw-b" type="number" step="0.01" value="0.75"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>Reranker</h3><span class="hint">None=不启用</span></div>
      <div class="form-row"><label>Provider</label><select id="rr-provider"><option value="">不启用</option><option value="bge_reranker_v2_m3">bge-reranker-v2-m3（本地）</option><option value="cohere">Cohere rerank</option></select><label>Top-K 重排</label><input id="rr-top-k" type="number" value="20"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>LLM</h3><span class="hint">默认 stub（开箱即用），生产改 openai_compat/vllm/ollama</span></div>
      <div class="form-row"><label>Provider</label><select id="llm-provider"><option value="stub">stub（测试）</option><option value="openai_compat">OpenAI 兼容</option><option value="vllm">vLLM（本地）</option><option value="ollama">Ollama（本地）</option></select><label>模型</label><input id="llm-model" placeholder="如 qwen2.5-32b-instruct"/></div>
      <div class="form-row"><label>Base URL</label><input id="llm-base-url" placeholder="http://127.0.0.1:8000/v1"/><label>API Key</label><input id="llm-api-key" type="password"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>RAG 模式与 Agent</h3></div>
      <div class="form-row"><label>Agentic 最大步数</label><input id="ag-max-steps" type="number" value="5"/><label>置信阈值</label><input id="ag-conf" type="number" step="0.01" value="0.8"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>切分策略</h3></div>
      <div class="form-row"><label>chunk_size</label><input id="ig-chunk-size" type="number" value="512"/><label>overlap</label><input id="ig-chunk-overlap" type="number" value="64"/></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>检索参数</h3></div>
      <div class="form-row"><label>Top-K</label><input id="rt-top-k" type="number" value="10"/><label>RRF k</label><input id="rt-rrf-k" type="number" value="60"/></div>
      <div class="form-row"><label>MMR Lambda</label><input id="rt-mmr-lambda" type="number" step="0.1" value="0.5"/><label class="check"><input type="checkbox" id="rt-use-mmr" checked/> 启用 MMR</label></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>当前配置 YAML</h3></div>
      <pre id="cfg-yaml" class="answer" style="max-height:400px;overflow:auto">加载中...</pre>
    </div>
  </section>

  <!-- 文档入库 -->
  <section class="page" id="page-ingest">
    <header class="page-head">
      <h1>文档入库</h1>
      <div class="actions"><button class="btn primary" onclick="refreshDocs()">刷新列表</button></div>
    </header>
    <div class="grid-2">
      <div class="card">
        <div class="card-head"><h3>上传文档</h3></div>
        <div class="dropzone" id="dropzone">
          <div class="dz-icon">⬆</div>
          <div class="dz-text">点击选择文件，或拖拽到此处</div>
          <div class="dz-sub">支持 PDF / Word / Excel / PPT / Markdown / HTML / 代码 / Notebook</div>
          <input type="file" id="file-input" multiple style="display:none"/>
        </div>
        <div class="form-row">
          <label>文件路径</label>
          <input id="ingest-source" placeholder="或直接输入文件路径"/>
          <button class="btn primary" onclick="ingestSource()">入库</button>
        </div>
        <div class="form-row">
          <label>租户</label>
          <input id="ingest-tenant" value="default"/>
          <label>访问组</label>
          <input id="ingest-groups" placeholder="逗号分隔，如 team_eng"/>
        </div>
        <div class="form-row">
          <label>知识库 ID</label>
          <input id="ingest-kb" placeholder="如 kb_finance"/>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h3>入库流水线</h3></div>
        <ol class="pipeline">
          <li class="done">解析 <span class="step-meta">LoaderRouter</span></li>
          <li class="done">切分 <span class="step-meta">ChunkerRouter（按 mime 路由）</span></li>
          <li class="done">向量化 <span class="step-meta">Embedder</span></li>
          <li class="done">入库 <span class="step-meta">VectorStore + KeywordStore</span></li>
        </ol>
        <div class="hint">增量更新：同 doc_id 先删后灌。</div>
      </div>
    </div>
    <div class="card">
      <div class="card-head"><h3>文档列表</h3></div>
      <table class="table">
        <thead><tr><th>doc_id</th><th>来源</th><th>租户</th><th>Chunks</th><th>操作</th></tr></thead>
        <tbody id="ingest-docs"><tr><td colspan="5" class="empty">加载中...</td></tr></tbody>
      </table>
    </div>
  </section>

  <!-- 检索调试 -->
  <section class="page" id="page-retrieve">
    <header class="page-head">
      <h1>检索调试</h1>
      <div class="actions"><button class="btn primary" onclick="runRetrieve()">检索</button><button class="btn ghost" onclick="runAnswer()">问答</button></div>
    </header>
    <div class="card">
      <div class="search-box">
        <input class="search-input" id="ret-query" placeholder="输入查询，例如：什么是 RAG?" value="什么是 RAG?"/>
        <select class="search-mode" id="ret-mode"><option value="auto">auto</option><option value="advanced">advanced</option><option value="agentic">agentic</option></select>
      </div>
      <div class="form-row">
        <label>租户</label><input id="ret-tenant" value="default" style="min-width:120px"/>
        <label>Top-K</label><input id="ret-topk" type="number" value="10" style="min-width:80px"/>
        <label>用户组</label><input id="ret-groups" placeholder="逗号分隔" style="min-width:140px"/>
      </div>
    </div>
    <div class="grid-debug">
      <div class="card">
        <div class="card-head"><h3>执行轨迹</h3><span id="ret-trace-meta" class="hint">—</span></div>
        <ol class="trace" id="ret-trace"><li class="empty">尚未运行</li></ol>
      </div>
      <div class="card">
        <div class="card-head"><h3>召回结果</h3><span id="ret-hits-meta" class="hint">—</span></div>
        <ul class="chunks" id="ret-chunks"><li class="empty">尚未运行</li></ul>
      </div>
    </div>
    <div class="card">
      <div class="card-head"><h3>最终回答</h3><span id="ret-ans-meta" class="hint">—</span></div>
      <div class="answer" id="ret-answer">尚未运行</div>
    </div>
  </section>

  <!-- 评估中心 -->
  <section class="page" id="page-evaluate">
    <header class="page-head">
      <h1>评估中心</h1>
      <div class="actions"><button class="btn primary" onclick="runEval()">运行评估</button></div>
    </header>
    <div class="card">
      <div class="card-head"><h3>内置 Benchmark</h3><span class="hint">mini：内置 6 文档 5 查询，无需下载</span></div>
      <table class="table">
        <thead><tr><th>数据集</th><th>语言</th><th>规模</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          <tr><td>mini</td><td>ZH</td><td>6 docs / 5 queries</td><td><span class="tag ok">就绪</span></td><td><button class="link" onclick="runEval('mini')">评估</button></td></tr>
          <tr><td>BEIR / SciFact</td><td>EN</td><td>5.4K</td><td><span class="tag">需下载（v2）</span></td><td><button class="link" disabled>暂未接入</button></td></tr>
          <tr><td>custom (golden.jsonl)</td><td>—</td><td>自定义</td><td><span class="tag">需 CLI</span></td><td><button class="link" disabled>暂未接入</button></td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <div class="card-head"><h3>评估结果 · mini</h3><span id="eval-meta" class="hint">尚未运行</span></div>
      <table class="table">
        <thead><tr><th>样本数</th><th>Recall@5</th><th>Recall@10</th><th>NDCG@10</th><th>MRR@10</th><th>P50 (ms)</th><th>P95 (ms)</th></tr></thead>
        <tbody id="eval-result"><tr><td colspan="7" class="empty">尚未运行</td></tr></tbody>
      </table>
    </div>
    <div class="card">
      <div class="card-head"><h3>每条样本</h3></div>
      <table class="table small">
        <thead><tr><th>query_id</th><th>query</th><th>latency_ms</th><th>Recall@5</th><th>Recall@10</th><th>命中 doc_ids</th></tr></thead>
        <tbody id="eval-samples"><tr><td colspan="6" class="empty">尚未运行</td></tr></tbody>
      </table>
    </div>
  </section>

  <!-- 监控 -->
  <section class="page" id="page-monitor">
    <header class="page-head">
      <h1>监控</h1>
      <div class="actions"><button class="btn ghost" onclick="toast('监控指标暂未接入，当前为静态样例','warn')">导出报告</button></div>
    </header>
    <div class="kpi-row">
      <div class="kpi"><div class="kpi-label">duplicate_rate</div><div class="kpi-value good" id="kpi-dup">—</div><div class="kpi-foot">阈值 &lt; 5%</div></div>
      <div class="kpi"><div class="kpi-label">invalid_rate</div><div class="kpi-value good" id="kpi-inv">—</div><div class="kpi-foot">阈值 &lt; 2%</div></div>
      <div class="kpi"><div class="kpi-label">retrieval_noise_rate</div><div class="kpi-value" id="kpi-noise">—</div><div class="kpi-foot">阈值 &lt; 15%</div></div>
      <div class="kpi"><div class="kpi-label">P95 retrieve</div><div class="kpi-value" id="kpi-p95">—</div><div class="kpi-foot">目标 &lt; 200ms</div></div>
      <div class="kpi"><div class="kpi-label">cache_hit_rate</div><div class="kpi-value" id="kpi-cache">—</div><div class="kpi-foot">越高越好</div></div>
      <div class="kpi"><div class="kpi-label">query_total</div><div class="kpi-value" id="kpi-qtotal">—</div><div class="kpi-foot">累计查询</div></div>
    </div>
    <div class="card">
      <div class="card-head"><h3>指标明细</h3><button class="btn ghost" onclick="loadMetrics()">刷新</button></div>
      <pre class="mono small" id="metrics-pre" style="max-height:240px;overflow:auto;background:#f7f9fc;padding:12px;border-radius:6px;">点击「刷新」加载 /metrics</pre>
    </div>
    <div class="card">
      <div class="card-head"><h3>最近查询审计</h3><button class="btn ghost" onclick="loadLogs()">刷新</button></div>
      <div class="muted small" id="logs-area">点击「刷新」加载最近 50 条 QueryLog</div>
    </div>
  </section>
</main>

<!-- 文档分块详情抽屉 -->
<aside class="drawer" id="doc-drawer">
  <div class="drawer-mask" data-close></div>
  <div class="drawer-panel">
    <header class="drawer-head">
      <div><h2 id="dd-title">文档分块详情</h2><div class="dd-sub" id="dd-sub">—</div></div>
      <button class="btn ghost" data-close>关闭</button>
    </header>
    <div class="drawer-body">
      <div class="dd-meta">
        <div class="dd-meta-row"><span class="dd-k">doc_id</span><span class="dd-v mono" id="dd-docid">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">租户</span><span class="dd-v" id="dd-tenant">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">来源</span><span class="dd-v" id="dd-source">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">访问组</span><span class="dd-v" id="dd-acl">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">Chunks</span><span class="dd-v" id="dd-chunks-count">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">meta</span><span class="dd-v mono" id="dd-meta">—</span></div>
      </div>
      <div class="dd-toolbar">
        <input class="dd-filter" id="dd-filter" placeholder="过滤 chunk 内容或章节..."/>
        <select class="dd-sort" id="dd-sort">
          <option value="order">按顺序</option>
          <option value="tokens">按 Token 降序</option>
          <option value="section">按章节分组</option>
        </select>
        <label class="check"><input type="checkbox" id="dd-parents"/> 仅父块</label>
        <label class="check"><input type="checkbox" id="dd-content" checked/> 展开内容</label>
      </div>
      <div class="dd-stats">
        <span>父块 <b id="dd-n-parent">—</b></span>
        <span>子块 <b id="dd-n-child">—</b></span>
        <span>平均 Token <b id="dd-avg-tok">—</b></span>
        <span>总 Token <b id="dd-sum-tok">—</b></span>
      </div>
      <div class="dd-chunks" id="dd-chunks"></div>
    </div>
  </div>
</aside>

<div class="toast" id="toast"></div>

<script>
const API = '';
let recentQueries = [];

function $(id){return document.getElementById(id);}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function toast(msg, level){
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast show' + (level ? ' '+level : '');
  setTimeout(()=>{ t.className = 'toast'; }, 3000);
}
function goto(page){
  location.hash = '#' + page;
}

// 路由
const items = document.querySelectorAll('.menu-item');
const pages = document.querySelectorAll('.page');
function route(){
  const hash = (location.hash || '#dashboard').slice(1);
  items.forEach(a => a.classList.toggle('active', a.dataset.page === hash));
  pages.forEach(p => p.classList.toggle('active', p.id === 'page-' + hash));
  if (hash === 'dashboard') loadDashboard();
  if (hash === 'config') loadConfig();
  if (hash === 'ingest') refreshDocs();
  if (hash === 'evaluate') {}
  if (hash === 'monitor') loadMetrics();
}
items.forEach(a => a.addEventListener('click', () => setTimeout(route, 0)));
window.addEventListener('hashchange', route);

// ===== 总览 =====
async function loadDashboard(){
  const r = await fetch(API + '/docs');
  const data = await r.json();
  const docs = data.docs || [];
  const totalChunks = docs.reduce((s, d) => s + (d.chunk_count||0), 0);
  $('dash-kpis').innerHTML = `
    <div class="kpi"><div class="kpi-label">文档总数</div><div class="kpi-value">${docs.length}</div><div class="kpi-foot">全部租户</div></div>
    <div class="kpi"><div class="kpi-label">Chunk 总数</div><div class="kpi-value">${totalChunks}</div><div class="kpi-foot">平均 ${docs.length?Math.round(totalChunks/docs.length):0} / 文档</div></div>
    <div class="kpi"><div class="kpi-label">租户数</div><div class="kpi-value">${new Set(docs.map(d=>d.tenant_id)).size}</div><div class="kpi-foot">—</div></div>
    <div class="kpi"><div class="kpi-label">最近查询</div><div class="kpi-value">${recentQueries.length}</div><div class="kpi-foot">本次会话</div></div>
  `;
  if (!docs.length) {
    $('dash-docs').innerHTML = '<tr><td colspan="4" class="empty">暂无文档，去 <a class="link" onclick="goto(\'ingest\')">入库</a> 灌一份</td></tr>';
  } else {
    $('dash-docs').innerHTML = docs.slice(0, 5).map(d => `
      <tr>
        <td class="mono" style="font-family:ui-monospace,Consolas,monospace;font-size:11px">${esc(d.doc_id)}</td>
        <td>${esc(d.tenant_id)}</td>
        <td>${d.chunk_count}</td>
        <td><button class="link" onclick="openDocDrawer('${esc(d.doc_id)}')">详情</button></td>
      </tr>`).join('');
  }
  if (!recentQueries.length) {
    $('dash-queries').innerHTML = '<li class="empty">去 <a class="link" onclick="goto(\'retrieve\')">检索调试</a> 试一次</li>';
  } else {
    $('dash-queries').innerHTML = recentQueries.slice(-5).reverse().map(q => `
      <li><div class="q-text">${esc(q.query)}</div><div class="q-meta">${q.mode} · ${q.latency_ms}ms · 置信 ${q.confidence}</div></li>`).join('');
  }
}

// ===== 配置管理 =====
async function loadConfig(){
  const r = await fetch(API + '/admin/config');
  const c = await r.json();
  $('emb-provider').value = c.embedder.provider;
  $('emb-model').value = c.embedder.model || '';
  $('emb-dim').value = c.embedder.dim || 128;
  $('emb-device').value = c.embedder.device || 'cpu';
  $('emb-base-url').value = c.embedder.base_url || '';
  $('emb-api-key').value = '';
  $('vs-provider').value = c.vector_store.provider;
  $('vs-uri').value = c.vector_store.uri || '';
  $('vs-prefix').value = c.vector_store.collection_prefix;
  $('kw-provider').value = c.keyword_store.provider;
  $('kw-k1').value = c.keyword_store.k1;
  $('kw-b').value = c.keyword_store.b;
  $('rr-provider').value = c.reranker.provider || '';
  $('rr-top-k').value = c.reranker.top_k;
  $('llm-provider').value = c.llm.provider || 'stub';
  $('llm-model').value = c.llm.model || '';
  $('llm-base-url').value = c.llm.base_url || '';
  $('llm-api-key').value = '';
  $('ag-max-steps').value = c.agent.max_steps;
  $('ag-conf').value = c.agent.conf_thresh;
  $('ig-chunk-size').value = c.ingest.chunk_size;
  $('ig-chunk-overlap').value = c.ingest.chunk_overlap;
  $('rt-top-k').value = c.retrieval.top_k;
  $('rt-rrf-k').value = c.retrieval.rrf_k;
  $('rt-mmr-lambda').value = c.retrieval.mmr_lambda;
  $('rt-use-mmr').checked = c.retrieval.use_mmr;
  $('side-tenant').textContent = c.tenant.default;
  const y = await fetch(API + '/admin/config.yaml');
  $('cfg-yaml').textContent = await y.text();
}
async function saveConfig(){
  const payload = {
    embedder: {
      provider: $('emb-provider').value,
      model: $('emb-model').value || null,
      dim: +$('emb-dim').value,
      device: $('emb-device').value,
      base_url: $('emb-base-url').value || null,
    },
    vector_store: { provider: $('vs-provider').value, uri: $('vs-uri').value || null, collection_prefix: $('vs-prefix').value },
    keyword_store: { provider: $('kw-provider').value, k1: +$('kw-k1').value, b: +$('kw-b').value },
    reranker: { provider: $('rr-provider').value || null, top_k: +$('rr-top-k').value },
    llm: { provider: $('llm-provider').value, model: $('llm-model').value || null, base_url: $('llm-base-url').value || null },
    agent: { max_steps: +$('ag-max-steps').value, conf_thresh: +$('ag-conf').value },
    ingest: { chunk_size: +$('ig-chunk-size').value, chunk_overlap: +$('ig-chunk-overlap').value },
    retrieval: { top_k: +$('rt-top-k').value, rrf_k: +$('rt-rrf-k').value, mmr_lambda: +$('rt-mmr-lambda').value, use_mmr: $('rt-use-mmr').checked },
  };
  const r = await fetch(API + '/admin/config', { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  if (r.ok) { toast('配置已保存（注：已实例化的 embedder/store 不会重建）'); loadConfig(); }
  else { toast('保存失败: ' + (await r.text()), 'bad'); }
}
function exportYaml(){
  fetch(API + '/admin/config.yaml').then(r => r.text()).then(t => {
    const blob = new Blob([t], { type: 'text/yaml' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'standard-rag-config.yaml';
    a.click();
  });
}

// ===== 文档入库 =====
const dropzone = $('dropzone');
const fileInput = $('file-input');
dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.style.borderColor = 'var(--primary)'; });
dropzone.addEventListener('dragleave', () => { dropzone.style.borderColor = ''; });
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.style.borderColor = '';
  if (e.dataTransfer.files.length) ingestFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) ingestFiles(fileInput.files);
  fileInput.value = '';
});
async function uploadOne(file){
  const fd = new FormData();
  fd.append('file', file);
  const r = await fetch(API + '/upload', { method: 'POST', body: fd });
  if (!r.ok) throw new Error('上传失败: ' + await r.text());
  return await r.json();
}
async function ingestFiles(fileList){
  const files = Array.from(fileList);
  if (!files.length) return;
  const tenant = $('ingest-tenant').value.trim() || 'default';
  const groups = $('ingest-groups').value.trim().split(',').map(s=>s.trim()).filter(Boolean);
  const kb = $('ingest-kb').value.trim();
  const meta = kb ? { kb_id: kb } : null;
  toast(`正在上传 ${files.length} 个文件...`);
  let ok = 0, fail = 0;
  for (const file of files){
    try {
      const up = await uploadOne(file);
      const r = await fetch(API + '/ingest', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ source: up.source, tenant_id: tenant, access_groups: groups, meta }) });
      if (r.ok) {
        const d = await r.json();
        ok++;
        toast(`${file.name} → ${d.doc_id} · ${d.chunk_count} chunks`);
      } else {
        fail++;
        toast(`${file.name} 入库失败: ${await r.text()}`, 'bad');
      }
    } catch(e) {
      fail++;
      toast(`${file.name} 上传失败: ${e.message}`, 'bad');
    }
  }
  toast(`完成：成功 ${ok} / 失败 ${fail}`, fail ? 'warn' : '');
  refreshDocs();
}
async function ingestSource(){
  const source = $('ingest-source').value.trim();
  if (!source) { toast('请填写文件路径', 'warn'); return; }
  const tenant = $('ingest-tenant').value.trim() || 'default';
  const groups = $('ingest-groups').value.trim().split(',').map(s=>s.trim()).filter(Boolean);
  const kb = $('ingest-kb').value.trim();
  const meta = kb ? { kb_id: kb } : null;
  const r = await fetch(API + '/ingest', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ source, tenant_id: tenant, access_groups: groups, meta }) });
  if (r.ok) {
    const d = await r.json();
    toast(`入库成功：${d.doc_id} · ${d.chunk_count} chunks`);
    refreshDocs();
  } else {
    toast('入库失败: ' + (await r.text()), 'bad');
  }
}
async function refreshDocs(){
  const r = await fetch(API + '/docs');
  const data = await r.json();
  const docs = data.docs || [];
  if (!docs.length) {
    $('ingest-docs').innerHTML = '<tr><td colspan="5" class="empty">暂无文档</td></tr>';
    return;
  }
  $('ingest-docs').innerHTML = docs.map(d => `
    <tr>
      <td class="mono" style="font-family:ui-monospace,Consolas,monospace;font-size:11px">${esc(d.doc_id)}</td>
      <td>${esc(d.source||'—')}</td>
      <td>${esc(d.tenant_id)}</td>
      <td>${d.chunk_count}</td>
      <td><button class="link" onclick="openDocDrawer('${esc(d.doc_id)}')">详情</button> <button class="link" onclick="deleteDoc('${esc(d.doc_id)}')">删除</button></td>
    </tr>`).join('');
}
async function deleteDoc(docId){
  if (!confirm(`确认删除 ${docId}？`)) return;
  const r = await fetch(API + '/docs/' + encodeURIComponent(docId), { method: 'DELETE' });
  if (r.ok) { toast(`已删除 ${docId}`); refreshDocs(); }
  else { toast('删除失败: ' + (await r.text()), 'bad'); }
}

// ===== 文档分块抽屉 =====
let currentDoc = null;
async function openDocDrawer(docId){
  const r = await fetch(API + '/docs/' + encodeURIComponent(docId));
  if (!r.ok) { toast('加载文档失败: ' + (await r.text()), 'bad'); return; }
  const doc = await r.json();
  currentDoc = doc;
  $('dd-title').textContent = doc.source || doc.doc_id;
  $('dd-sub').textContent = doc.doc_id;
  $('dd-docid').textContent = doc.doc_id;
  $('dd-tenant').textContent = doc.tenant_id;
  $('dd-source').textContent = doc.source || '—';
  $('dd-acl').textContent = (doc.access_groups||[]).join(', ') || '—';
  $('dd-chunks-count').textContent = doc.chunk_count;
  $('dd-meta').textContent = JSON.stringify(doc.meta||{});
  renderChunks();
  $('doc-drawer').classList.add('open');
}
function renderChunks(){
  if (!currentDoc) return;
  let list = (currentDoc.chunks||[]).slice();
  const q = ($('dd-filter').value || '').trim().toLowerCase();
  if (q) list = list.filter(c => (c.content||'').toLowerCase().includes(q) || (c.section||'').toLowerCase().includes(q) || (c.chunk_id||'').toLowerCase().includes(q));
  if ($('dd-parents').checked) list = list.filter(c => !c.parent_chunk_id);
  if ($('dd-sort').value === 'tokens') list.sort((a,b)=>(b.tokens||0)-(a.tokens||0));
  else if ($('dd-sort').value === 'section') list.sort((a,b)=>(a.section||'').localeCompare(b.section||''));
  const parents = list.filter(c => !c.parent_chunk_id).length;
  const children = list.length - parents;
  const totalTok = list.reduce((s,c)=>s+(c.tokens||0), 0);
  $('dd-n-parent').textContent = parents;
  $('dd-n-child').textContent = children;
  $('dd-avg-tok').textContent = list.length ? Math.round(totalTok/list.length) : 0;
  $('dd-sum-tok').textContent = totalTok;
  const container = $('dd-chunks');
  if (!list.length) { container.innerHTML = '<div class="dd-empty">无匹配 chunk</div>'; return; }
  container.innerHTML = list.map(c => {
    const isParent = !c.parent_chunk_id;
    const cls = ['dd-chunk', isParent ? 'parent' : 'child'];
    if (!$('dd-content').checked) cls.push('collapsed');
    const tags = [
      isParent ? '<span class="dd-ch-tag parent-tag">PARENT</span>' : '<span class="dd-ch-tag">CHILD</span>',
      c.is_table ? '<span class="dd-ch-tag" style="background:var(--tag-warn-bg);color:var(--warn)">TABLE</span>' : ''
    ].join('');
    return `<div class="${cls.join(' ')}">
      <div class="dd-ch-head">
        <span class="dd-ch-id">${esc(c.chunk_id)}</span>${tags}
        <span class="dd-ch-section">${esc(c.section||'')}</span>
        <span class="dd-ch-tokens">${c.tokens||0} tok</span>
      </div>
      <div class="dd-ch-body">${esc(c.content||'')}</div>
      <span class="dd-ch-expand" data-toggle>${$('dd-content').checked?'收起':'展开'}</span>
    </div>`;
  }).join('');
  container.querySelectorAll('[data-toggle]').forEach(el => {
    el.addEventListener('click', () => {
      const card = el.closest('.dd-chunk');
      card.classList.toggle('collapsed');
      el.textContent = card.classList.contains('collapsed') ? '展开' : '收起';
    });
  });
}
$('dd-filter').addEventListener('input', renderChunks);
$('dd-sort').addEventListener('change', renderChunks);
$('dd-parents').addEventListener('change', renderChunks);
$('dd-content').addEventListener('change', renderChunks);
document.querySelectorAll('[data-close]').forEach(el => el.addEventListener('click', () => $('doc-drawer').classList.remove('open')));

// ===== 检索调试 =====
async function runRetrieve(){
  const t0 = performance.now();
  const body = {
    query: $('ret-query').value,
    tenant_id: $('ret-tenant').value || 'default',
    top_k: +$('ret-topk').value || 10,
    user_groups: ($('ret-groups').value||'').split(',').map(s=>s.trim()).filter(Boolean),
  };
  const r = await fetch(API + '/retrieve', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const dt = (performance.now() - t0).toFixed(0);
  if (!r.ok) { toast('检索失败: ' + (await r.text()), 'bad'); return; }
  const data = await r.json();
  const results = data.results || [];
  $('ret-trace-meta').textContent = `${dt} ms · ${results.length} hits`;
  $('ret-trace').innerHTML = `<li><div class="trace-step">检索</div><div class="trace-body">HybridRetriever（BM25 + Dense + RRF + MMR）· 召回 ${results.length} chunks</div></li>`;
  $('ret-hits-meta').textContent = `${results.length} hits`;
  $('ret-chunks').innerHTML = results.length ? results.map((r,i) => `
    <li>
      <div class="ch-head">
        <span class="ch-rank">${i+1}</span>
        <span class="ch-score">${r.score.toFixed(3)}</span>
        <span class="ch-src">${esc(r.doc_id)} · ${esc(r.section||'')}</span>
      </div>
      <div class="ch-body">${esc(r.content.slice(0, 200))}${r.content.length>200?'...':''}</div>
      <div class="ch-meta">${JSON.stringify(r.scores||{})}</div>
    </li>`).join('') : '<li class="empty">无召回</li>';
  $('ret-answer').textContent = '（点击"问答"按钮生成答案）';
  $('ret-ans-meta').textContent = '—';
  recentQueries.push({ query: body.query, mode: 'retrieve', latency_ms: dt, confidence: '-' });
}
async function runAnswer(){
  const t0 = performance.now();
  const body = {
    query: $('ret-query').value,
    tenant_id: $('ret-tenant').value || 'default',
    top_k: +$('ret-topk').value || 10,
    user_groups: ($('ret-groups').value||'').split(',').map(s=>s.trim()).filter(Boolean),
    mode: $('ret-mode').value,
  };
  const r = await fetch(API + '/answer', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const dt = (performance.now() - t0).toFixed(0);
  if (!r.ok) { toast('问答失败: ' + (await r.text()), 'bad'); return; }
  const data = await r.json();
  $('ret-trace-meta').textContent = `${data.mode} · ${dt} ms · 置信 ${data.confidence.toFixed(3)}`;
  $('ret-trace').innerHTML = (data.trace||[]).map(t => `<li><div class="trace-step">${esc(t.step||'')}</div><div class="ch-body">${esc(JSON.stringify(t, null, 2))}</div></li>`).join('');
  $('ret-hits-meta').textContent = `${(data.results||[]).length} hits`;
  $('ret-chunks').innerHTML = (data.results||[]).length ? data.results.map((r,i) => `
    <li>
      <div class="ch-head"><span class="ch-rank">${i+1}</span><span class="ch-score">${r.score.toFixed(3)}</span><span class="ch-src">${esc(r.doc_id)} · ${esc(r.section||'')}</span></div>
      <div class="ch-body">${esc((r.content||'').slice(0,200))}</div>
    </li>`).join('') : '<li class="empty">无召回</li>';
  $('ret-answer').textContent = data.answer || '(空)';
  $('ret-ans-meta').textContent = `mode=${data.mode} · confidence=${data.confidence.toFixed(3)}`;
  recentQueries.push({ query: body.query, mode: data.mode, latency_ms: dt, confidence: data.confidence.toFixed(2) });
}

// ===== 评估中心 =====
async function runEval(benchmark){
  benchmark = benchmark || 'mini';
  $('eval-meta').textContent = '运行中...';
  $('eval-result').innerHTML = '<tr><td colspan="7" class="empty">运行中...</td></tr>';
  $('eval-samples').innerHTML = '<tr><td colspan="6" class="empty">运行中...</td></tr>';
  const t0 = performance.now();
  const r = await fetch(API + '/admin/eval?benchmark=' + encodeURIComponent(benchmark) + '&top_k=10', { method: 'POST' });
  const dt = (performance.now() - t0).toFixed(0);
  if (!r.ok) { toast('评估失败: ' + (await r.text()), 'bad'); return; }
  const d = await r.json();
  $('eval-meta').textContent = `${benchmark} · ${dt} ms`;
  $('eval-result').innerHTML = `<tr>
    <td>${d.num_samples}</td>
    <td>${d.recall_at_5}</td>
    <td>${d.recall_at_10}</td>
    <td>${d.ndcg_at_10}</td>
    <td>${d.mrr_at_10}</td>
    <td>${d.latency_p50_ms}</td>
    <td>${d.latency_p95_ms}</td>
  </tr>`;
  $('eval-samples').innerHTML = (d.per_sample||[]).map(s => `
    <tr>
      <td>${esc(s.query_id)}</td>
      <td>${esc(s.query)}</td>
      <td>${s.latency_ms}</td>
      <td>${s.recall_at_5}</td>
      <td>${s.recall_at_10}</td>
      <td>${esc((s.hit_doc_ids||[]).join(', '))}</td>
    </tr>`).join('');
  toast(`评估完成：Recall@10=${d.recall_at_10}`);
}

// ===== 监控 =====
async function loadMetrics(){
  try {
    const r = await fetch(API + '/metrics');
    const m = await r.json();
    const fmt = v => (v === undefined || v === null) ? '—' : (typeof v === 'number' ? (v >= 1 ? v.toFixed(0) : (v*100).toFixed(1) + '%') : v);
    const setK = (id, v) => { const el = $(id); if (el) el.textContent = v; };
    setK('kpi-dup', m.duplicate_rate !== undefined ? (m.duplicate_rate*100).toFixed(2)+'%' : '—');
    setK('kpi-inv', m.invalid_rate !== undefined ? (m.invalid_rate*100).toFixed(2)+'%' : '—');
    setK('kpi-noise', m.retrieval_noise_rate !== undefined ? (m.retrieval_noise_rate*100).toFixed(2)+'%' : '—');
    setK('kpi-p95', m.retrieve_p95_ms !== undefined ? m.retrieve_p95_ms.toFixed(0)+'ms' : '—');
    setK('kpi-cache', m.cache_hit_rate !== undefined ? (m.cache_hit_rate*100).toFixed(1)+'%' : '—');
    setK('kpi-qtotal', m.query_total !== undefined ? m.query_total : '—');
    const pre = $('metrics-pre');
    if (pre) pre.textContent = JSON.stringify(m, null, 2);
    loadLogs();
  } catch (e) { toast('加载监控失败: ' + e.message, 'warn'); }
}
async function loadLogs(){
  try {
    const r = await fetch(API + '/query_logs?limit=20');
    const data = await r.json();
    const logs = data.logs || [];
    const area = $('logs-area');
    if (!area) return;
    if (!logs.length) { area.textContent = '暂无查询日志'; return; }
    area.innerHTML = '<table class="table"><thead><tr><th>时间</th><th>租户</th><th>mode</th><th>query</th><th>延迟</th><th>命中</th><th>cache</th></tr></thead><tbody>'
      + logs.slice().reverse().map(l => {
        const ts = new Date(l.created_at*1000).toLocaleTimeString();
        const q = (l.query||'').slice(0,40);
        return `<tr><td class="mono">${ts}</td><td>${l.tenant_id}</td><td>${l.mode}</td><td>${q}</td><td class="mono">${l.latency_ms.toFixed(0)}ms</td><td>${l.retrieved_chunk_ids.length}</td><td>${l.cache_hit?'✓':''}</td></tr>`;
      }).join('') + '</tbody></table>';
  } catch (e) { toast('加载日志失败: ' + e.message, 'warn'); }
}

// 初始化
route();
</script>
</body>
</html>
"""
