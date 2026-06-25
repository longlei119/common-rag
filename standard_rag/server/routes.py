"""业务路由：/health /upload /ingest /retrieve /answer /docs /metrics /query_logs /admin/traces /admin/eval。

设计文档 §4 第 144 行。所有路由接收 rag: RAGClient 实例。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from standard_rag.core.types import Document
from standard_rag.evaluate.benchmarks import build_benchmark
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


def register_routes(app: FastAPI, rag: RAGClient) -> None:
    """把所有业务路由注册到 app。"""

    @app.get("/health")
    def health():
        return {"status": "ok", "version": "0.1.0"}

    @app.post("/upload")
    async def upload(file: UploadFile = File(...)):
        """接收网页上传的文件，保存到 upload_dir，返回 source 路径供 /ingest 使用。"""
        upload_dir = Path(rag.settings.ingest.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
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


def _result_to_dict(r) -> dict:
    return {
        "chunk_id": r.chunk.chunk_id,
        "doc_id": r.chunk.doc_id,
        "score": r.score,
        "scores": r.scores,
        "content": r.chunk.content,
        "section": r.chunk.section,
        "tenant_id": r.chunk.tenant_id,
        "meta": r.chunk.meta,
    }


def _chunk_to_dict(c) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "content": c.content,
        "section": c.section,
        "tenant_id": c.tenant_id,
        "access_groups": c.access_groups,
        "meta": c.meta,
    }


def _all_chunks(rag: RAGClient) -> list:
    """聚合所有 store 中的 chunks（兼容 InMemoryVectorStore）。"""
    chunks: list = []
    vs = rag.vector_store
    if hasattr(vs, "_chunks"):
        chunks.extend(vs._chunks.values())
    # BM25 store 也可能持有 chunk
    ks = rag.keyword_store
    if hasattr(ks, "_chunks"):
        for c in ks._chunks.values():
            if not any(x.chunk_id == c.chunk_id for x in chunks):
                chunks.append(c)
    return chunks
