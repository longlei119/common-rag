"""业务路由：/health /upload /ingest /retrieve /answer /docs /metrics /query_logs /admin/traces /admin/eval。

设计文档 §4 第 144 行。所有路由接收 rag: RAGClient 实例。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel

from standard_rag.core.types import Document
from standard_rag.evaluate.benchmarks import build_benchmark
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.evaluate.ragas_runner import RagasEvalError, RagasEvalRunner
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
    use_mmr: bool | None = None
    use_cache: bool | None = None


class AnswerRequest(BaseModel):
    query: str
    tenant_id: str | None = None
    top_k: int | None = None
    kb_ids: list[str] | None = None
    user_groups: list[str] | None = None
    mode: str = "auto"
    use_mmr: bool | None = None
    use_cache: bool | None = None


def _default_eval_tenant(benchmark: str) -> str:
    if benchmark == "dureader_5k":
        return "dureader_5k"
    return f"eval_{benchmark}"


def _current_vector_collection(rag: RAGClient) -> str:
    vs = getattr(rag, "vector_store", None)
    collection = getattr(vs, "collection_name", None)
    if collection:
        return str(collection)
    settings = getattr(rag, "settings", None)
    vector_store = getattr(settings, "vector_store", None)
    if vector_store is None:
        return "unknown"
    return (
        getattr(vector_store, "collection_name", None)
        or f"{getattr(vector_store, 'collection_prefix', 'stdrag_')}default"
    )


def _raise_if_eval_returned_no_hits(
    *,
    benchmark: str,
    tenant_id: str,
    result: dict,
    rag: RAGClient,
) -> None:
    samples = result.get("per_sample") or []
    if not samples:
        return
    if any(s.get("hit_doc_ids") for s in samples):
        return
    collection = _current_vector_collection(rag)
    raise HTTPException(
        status_code=400,
        detail=(
            f"Benchmark '{benchmark}' produced zero retrieved documents for tenant_id='{tenant_id}' "
            f"in vector collection '{collection}'. Check that the benchmark corpus was ingested into "
            "the same collection, with the same tenant_id and embedding dimension as the running service."
        ),
    )


def _raise_if_no_eval_samples(
    *,
    benchmark: str,
    queries: dict,
    qrels: dict,
) -> None:
    if any(qrels.get(qid) for qid in queries):
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"Benchmark '{benchmark}' has no evaluation samples. "
            f"Loaded queries={len(queries)}, qrels={len(qrels)}. "
            "For dureader_5k, ensure data/dureader_5k/qrels.tsv exists and "
            "~/.cache/standard-rag/benchmarks/dureader/queries.jsonl exists."
        ),
    )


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
            use_mmr=req.use_mmr, use_cache=req.use_cache,
        )
        # 返回 trace 信息
        trace = None
        if hasattr(rag.retriever, 'last_trace') and rag.retriever.last_trace:
            trace = {
                "steps": [
                    {
                        "step": s.step,
                        "latency_ms": s.latency_ms,
                        "params": s.params,
                        "input_count": s.input_count,
                        "output_count": s.output_count,
                        "details": s.details,
                    }
                    for s in rag.retriever.last_trace.steps
                ],
                "total_latency_ms": rag.retriever.last_trace.total_latency_ms,
                "cache_hit": rag.retriever.last_trace.cache_hit,
            }
        return {"results": [_result_to_dict(r) for r in results], "trace": trace}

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
            mode=req.mode, use_mmr=req.use_mmr, return_trace=True,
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
    def list_docs(
        tenant_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
        keyword: str | None = None,
        file_type: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ):
        """列出所有文档（分页，支持搜索筛选）。"""
        result = rag.meta_store.list_docs(
            tenant_id,
            page=page,
            page_size=page_size,
            keyword=keyword,
            file_type=file_type,
            start_date=start_date,
            end_date=end_date,
        )
        # 补充 chunk_count
        for d in result["docs"]:
            d["chunk_count"] = rag.meta_store.count_chunks(d["doc_id"])
        return result

    @app.get("/docs/{doc_id}")
    def get_doc(doc_id: str):
        """文档详情：元信息 + 所有 chunks（从 SQLite 查询）。"""
        doc = rag.meta_store.get_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"doc_id={doc_id} 不存在")
        chunks = rag.meta_store.list_chunks(doc_id)
        doc["chunks"] = chunks
        doc["chunk_count"] = len(chunks)
        return doc

    @app.get("/docs/{doc_id}/file")
    def get_doc_file(doc_id: str):
        """查看文档原文件。"""
        doc = rag.meta_store.get_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"doc_id={doc_id} 不存在")
        path = Path(doc.get("source") or "")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="原文件不存在或当前服务无法访问")
        return FileResponse(
            path,
            filename=path.name,
            media_type=doc.get("mime") or None,
            content_disposition_type="inline",
        )

    @app.get("/docs/{doc_id}/preview")
    async def get_doc_preview(doc_id: str):
        """预览文档（转换为 HTML）。"""
        doc = rag.meta_store.get_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"doc_id={doc_id} 不存在")

        path = Path(doc.get("source") or "")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="原文件不存在或当前服务无法访问")

        # 根据文件类型处理
        ext = path.suffix.lower()
        mime = doc.get("mime") or ""

        # Word 文档转换为 HTML
        if ext == ".docx" or "wordprocessingml" in mime:
            try:
                from docx import Document
                doc_obj = Document(str(path))

                html_parts = ['<!DOCTYPE html>', '<html>', '<head>',
                              '<meta charset="utf-8">',
                              '<style>',
                              'body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; padding: 20px; max-width: 800px; margin: 0 auto; background: #f5f5f5; }',
                              '.content { background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }',
                              'h1 { color: #333; border-bottom: 2px solid #4f7cff; padding-bottom: 10px; margin-top: 0; }',
                              'h2 { color: #555; border-bottom: 1px solid #ddd; padding-bottom: 5px; margin-top: 20px; }',
                              'h3 { color: #666; margin-top: 15px; }',
                              'p { margin: 12px 0; line-height: 1.8; color: #333; }',
                              'table { border-collapse: collapse; width: 100%; margin: 15px 0; }',
                              'td, th { border: 1px solid #ddd; padding: 10px; text-align: left; }',
                              'th { background-color: #f8f9fa; font-weight: 600; }',
                              'tr:nth-child(even) { background-color: #f8f9fa; }',
                              '</style>',
                              '</head>', '<body>', '<div class="content">']

                for para in doc_obj.paragraphs:
                    text = para.text.strip()
                    if not text:
                        continue

                    style_name = (para.style.name or '').lower()

                    if 'heading 1' in style_name or '标题 1' in style_name:
                        html_parts.append(f'<h1>{text}</h1>')
                    elif 'heading 2' in style_name or '标题 2' in style_name:
                        html_parts.append(f'<h2>{text}</h2>')
                    elif 'heading 3' in style_name or '标题 3' in style_name:
                        html_parts.append(f'<h3>{text}</h3>')
                    elif 'heading' in style_name or '标题' in style_name:
                        html_parts.append(f'<h3>{text}</h3>')
                    else:
                        html_parts.append(f'<p>{text}</p>')

                # 处理表格
                for table in doc_obj.tables:
                    html_parts.append('<table>')
                    for i, row in enumerate(table.rows):
                        cells = [cell.text.strip() for cell in row.cells]
                        if i == 0:
                            html_parts.append('<thead><tr>')
                            for cell in cells:
                                html_parts.append(f'<th>{cell}</th>')
                            html_parts.append('</tr></thead><tbody>')
                        else:
                            html_parts.append('<tr>')
                            for cell in cells:
                                html_parts.append(f'<td>{cell}</td>')
                            html_parts.append('</tr>')
                    html_parts.append('</tbody></table>')

                html_parts.append('</div></body></html>')
                html_content = '\n'.join(html_parts)

                from fastapi.responses import HTMLResponse
                return HTMLResponse(content=html_content)

            except Exception as e:
                raise HTTPException(status_code=500, detail=f"转换失败: {str(e)}")

        # Excel 文档转换为 HTML
        elif ext == ".xlsx" or "spreadsheetml" in mime:
            try:
                from openpyxl import load_workbook
                wb = load_workbook(str(path), read_only=True, data_only=True)

                html_parts = ['<!DOCTYPE html>', '<html>', '<head>',
                              '<meta charset="utf-8">',
                              '<style>',
                              'body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; padding: 20px; background: #f5f5f5; }',
                              '.content { background: white; padding: 30px; border-radius: 8px; }',
                              'h2 { color: #4f7cff; margin-top: 0; }',
                              'table { border-collapse: collapse; width: 100%; margin: 10px 0; }',
                              'td, th { border: 1px solid #ddd; padding: 8px; text-align: left; }',
                              'th { background-color: #f8f9fa; }',
                              '</style>',
                              '</head>', '<body>', '<div class="content">']

                for ws in wb.worksheets:
                    html_parts.append(f'<h2>Sheet: {ws.title}</h2>')
                    html_parts.append('<table>')
                    for i, row in enumerate(ws.iter_rows(values_only=True)):
                        if i == 0:
                            html_parts.append('<thead><tr>')
                            for cell in row:
                                html_parts.append(f'<th>{cell if cell is not None else ""}</th>')
                            html_parts.append('</tr></thead><tbody>')
                        else:
                            if any(c is not None for c in row):
                                html_parts.append('<tr>')
                                for cell in row:
                                    html_parts.append(f'<td>{cell if cell is not None else ""}</td>')
                                html_parts.append('</tr>')
                    html_parts.append('</tbody></table>')

                wb.close()
                html_parts.append('</div></body></html>')
                html_content = '\n'.join(html_parts)

                from fastapi.responses import HTMLResponse
                return HTMLResponse(content=html_content)

            except Exception as e:
                raise HTTPException(status_code=500, detail=f"转换失败: {str(e)}")

        # 其他文件类型：返回原文件或错误提示
        else:
            # 尝试直接打开
            return FileResponse(
                path,
                filename=path.name,
                media_type=mime or None,
                content_disposition_type="inline",
            )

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

    @app.get("/admin/eval")
    @app.post("/admin/eval")
    def run_eval(benchmark: str = "mini", top_k: int = 10, skip_ingest: bool = False, tenant_id: str | None = None):
        """跑 benchmark 评估，返回指标报告。支持 mini / mteb_zh / dureader / dureader_5k。

        Args:
            benchmark: 数据集名称
            top_k: 检索 top_k
            skip_ingest: 是否跳过数据灌入（假设数据已灌入，适用于 dureader_5k 等大数据集）
            tenant_id: 指定 tenant_id（默认为 eval_{benchmark}，dureader_5k 使用 default）
        """
        bm = build_benchmark(benchmark)
        if bm is None:
            raise HTTPException(
                status_code=400,
                detail=f"未知 benchmark '{benchmark}'；支持：mini / mteb_zh / dureader / dureader_5k",
            )
        try:
            corpus, queries, qrels = bm.load()
        except NotImplementedError as e:
            raise HTTPException(status_code=404, detail=str(e))

        # 确定 tenant_id
        # dureader_5k 使用已灌入的 test512 数据（tenant_id=test512）
        if tenant_id is None:
            tenant_id = _default_eval_tenant(benchmark)

        # 灌入数据（除非 skip_ingest=True 或 corpus 为空）
        if not skip_ingest and corpus:
            # 检查是否已灌入（避免重复）
            existing_count = rag.meta_store.list_docs(
                tenant_id=tenant_id, page=1, page_size=1,
            )["total"]

            if existing_count < len(corpus):
                # 需要灌入
                for doc_id, text in corpus.items():
                    rag.ingest_pipeline.ingest_document(Document(
                        doc_id=doc_id, source=f"{benchmark}://{doc_id}", mime="text/plain",
                        content=text, tenant_id=tenant_id,
                    ))

        samples = [
            GoldenSample(query_id=qid, query=q, positive_doc_ids=qrels[qid])
            for qid, q in queries.items()
            if qrels.get(qid)
        ]
        _raise_if_no_eval_samples(
            benchmark=benchmark, queries=queries, qrels=qrels,
        )
        runner = EvalRunner(
            retriever=rag.retriever, samples=samples,
            top_k=top_k, tenant_id=tenant_id,
        )
        report = runner.run()
        result = report.to_dict()
        result["benchmark"] = benchmark
        result["tenant_id"] = tenant_id
        result["collection"] = _current_vector_collection(rag)
        _raise_if_eval_returned_no_hits(
            benchmark=benchmark, tenant_id=tenant_id, result=result, rag=rag,
        )

        # 保存评估结果到数据库
        eval_id = rag.meta_store.save_eval_result(benchmark, result)
        result["id"] = eval_id

        return result

    @app.post("/admin/eval/ragas")
    @app.get("/admin/eval/ragas")
    def run_ragas_eval(
        benchmark: str = "mini",
        top_k: int | None = None,
        sample_size: int | None = None,
        skip_ingest: bool = False,
        tenant_id: str | None = None,
    ):
        bm = build_benchmark(benchmark)
        if bm is None:
            raise HTTPException(status_code=400, detail=f"未知 benchmark '{benchmark}'")
        try:
            corpus, queries, qrels = bm.load()
        except NotImplementedError as e:
            raise HTTPException(status_code=404, detail=str(e))

        if tenant_id is None:
            tenant_id = _default_eval_tenant(benchmark)

        if not skip_ingest and corpus:
            existing_count = rag.meta_store.list_docs(
                tenant_id=tenant_id, page=1, page_size=1,
            )["total"]
            if existing_count < len(corpus):
                for doc_id, text in corpus.items():
                    rag.ingest_pipeline.ingest_document(Document(
                        doc_id=doc_id, source=f"{benchmark}://{doc_id}", mime="text/plain",
                        content=text, tenant_id=tenant_id,
                    ))

        samples = [
            GoldenSample(query_id=qid, query=q, positive_doc_ids=qrels[qid])
            for qid, q in queries.items()
            if qrels.get(qid)
        ]
        _raise_if_no_eval_samples(
            benchmark=benchmark, queries=queries, qrels=qrels,
        )
        runner = RagasEvalRunner(
            rag=rag,
            samples=samples,
            corpus=corpus,
            tenant_id=tenant_id,
            config=rag.settings.ragas,
            top_k=top_k,
            sample_size=sample_size,
        )
        try:
            result = runner.run()
        except RagasEvalError as e:
            raise HTTPException(status_code=400, detail=str(e))
        result["benchmark"] = benchmark
        result["tenant_id"] = tenant_id
        result["eval_type"] = "ragas"

        # 保存 RAGAS 评估结果到数据库
        eval_id = rag.meta_store.save_ragas_eval_result(benchmark, tenant_id, result)
        result["id"] = eval_id

        return result

    @app.post("/admin/eval/ragas/tenant")
    @app.get("/admin/eval/ragas/tenant")
    def run_ragas_eval_for_tenant(
        tenant_id: str,
        benchmark: str = "tenant_docs",
        top_k: int | None = None,
        sample_size: int | None = None,
    ):
        """Run RAGAS against documents already ingested for a tenant.

        This is useful for business datasets imported through /api/file-import/*
        where there is no public benchmark qrels file. Each selected document is
        treated as the reference document for one generated question.
        """
        docs_result = rag.meta_store.list_docs(
            tenant_id=tenant_id,
            page=1,
            page_size=max(sample_size or rag.settings.ragas.sample_size, 1),
        )
        docs = docs_result.get("docs", [])
        if not docs:
            raise HTTPException(status_code=404, detail=f"No documents found for tenant_id={tenant_id}")

        corpus: dict[str, str] = {}
        samples: list[GoldenSample] = []
        for i, doc in enumerate(docs, start=1):
            doc_id = doc["doc_id"]
            chunks = rag.meta_store.list_chunks(doc_id)
            reference = "\n".join(c.get("content") or "" for c in chunks[:5])
            if not reference.strip():
                continue
            title = doc.get("doc_name") or doc.get("source") or doc_id
            corpus[doc_id] = reference
            samples.append(GoldenSample(
                query_id=f"tenant_{i:04d}",
                query=f"Summarize the key analysis requirements in {title}.",
                positive_doc_ids=[doc_id],
            ))

        if not samples:
            raise HTTPException(status_code=400, detail=f"No usable chunks found for tenant_id={tenant_id}")

        runner = RagasEvalRunner(
            rag=rag,
            samples=samples,
            corpus=corpus,
            tenant_id=tenant_id,
            config=rag.settings.ragas,
            top_k=top_k,
            sample_size=sample_size,
        )
        try:
            result = runner.run()
        except RagasEvalError as e:
            raise HTTPException(status_code=400, detail=str(e))
        result["benchmark"] = benchmark
        result["tenant_id"] = tenant_id
        result["eval_type"] = "ragas"

        eval_id = rag.meta_store.save_ragas_eval_result(benchmark, tenant_id, result)
        result["id"] = eval_id
        return result

    @app.get("/admin/eval/ragas/history")
    def list_ragas_eval_history(benchmark: str | None = None, limit: int = 20):
        """列出 RAGAS 评估历史记录。"""
        results = rag.meta_store.list_eval_results(benchmark, eval_type="ragas", limit=limit)
        return {"results": results, "total": len(results)}

    @app.get("/admin/eval/ragas/latest")
    def get_ragas_eval_latest(benchmark: str | None = None):
        """获取最近的 RAGAS 评估结果。"""
        result = rag.meta_store.get_latest_eval_result(benchmark, eval_type="ragas")
        if result is None:
            raise HTTPException(status_code=404, detail="暂无 RAGAS 评估记录")
        return result

    @app.get("/admin/eval/history")
    def list_eval_history(benchmark: str | None = None, limit: int = 20):
        """列出评估历史记录。"""
        results = rag.meta_store.list_eval_results(benchmark, limit)
        return {"results": results, "total": len(results)}

    @app.get("/admin/eval/latest")
    def get_eval_latest(benchmark: str | None = None):
        """获取最近的评估结果。"""
        result = rag.meta_store.get_latest_eval_result(benchmark)
        if result is None:
            raise HTTPException(status_code=404, detail="暂无评估记录")
        return result

    @app.get("/admin/golden")
    def list_golden(benchmark: str = "dureader", page: int = 1, page_size: int = 20):
        """列出测试集 golden dataset（queries + qrels）。

        Args:
            benchmark: 数据集名称
            page: 页码
            page_size: 每页数量

        Returns:
            {
                "total": 总数,
                "page": 当前页,
                "page_size": 每页数量,
                "samples": [
                    {
                        "query_id": "xxx",
                        "query": "问题内容",
                        "positive_doc_ids": ["doc1", "doc2"],
                        "positive_docs_available": True/False  # 相关文档是否已灌入
                    }
                ]
            }
        """
        bm = build_benchmark(benchmark)
        if bm is None:
            raise HTTPException(status_code=400, detail=f"未知 benchmark '{benchmark}'")

        try:
            corpus, queries, qrels = bm.load()
        except NotImplementedError as e:
            raise HTTPException(status_code=404, detail=str(e))

        # 检查已灌入的文档（查询全部，不分页）
        ingested_doc_ids = _list_doc_ids(rag)

        # 构建 samples
        all_samples = []
        for qid, q in queries.items():
            pos_doc_ids = qrels.get(qid, [])
            if pos_doc_ids:
                # 检查相关文档是否已灌入
                available = any(doc_id in ingested_doc_ids for doc_id in pos_doc_ids)
                all_samples.append({
                    "query_id": qid,
                    "query": q,
                    "positive_doc_ids": pos_doc_ids,
                    "positive_docs_available": available,
                    "positive_docs_count": len(pos_doc_ids),
                })

        # 分页
        total = len(all_samples)
        start = (page - 1) * page_size
        end = min(start + page_size, total)
        samples = all_samples[start:end]

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
            "available_count": sum(1 for s in all_samples if s["positive_docs_available"]),
            "samples": samples,
        }

    @app.get("/admin/golden/{query_id}")
    def get_golden_sample(query_id: str, benchmark: str = "dureader"):
        """获取单个测试样本详情，包括检索结果对比。

        Returns:
            {
                "query_id": "xxx",
                "query": "问题",
                "positive_doc_ids": ["doc1", ...],
                "positive_docs": [{"doc_id": "xxx", "content": "..."}],
                "retrieved_results": [...]  # 实际检索结果
            }
        """
        bm = build_benchmark(benchmark)
        if bm is None:
            raise HTTPException(status_code=400, detail=f"未知 benchmark '{benchmark}'")

        try:
            corpus, queries, qrels = bm.load()
        except NotImplementedError as e:
            raise HTTPException(status_code=404, detail=str(e))

        if query_id not in queries:
            raise HTTPException(status_code=404, detail=f"query_id={query_id} 不存在")

        query_text = queries[query_id]
        pos_doc_ids = qrels.get(query_id, [])

        # 相关文档内容
        positive_docs = []
        for doc_id in pos_doc_ids:
            if doc_id in corpus:
                positive_docs.append({
                    "doc_id": doc_id,
                    "content": corpus[doc_id][:500] + "..." if len(corpus[doc_id]) > 500 else corpus[doc_id],
                })

        # 执行检索
        try:
            results = rag.retrieve(query_text, tenant_id="dureader", top_k=10)
            retrieved = [
                {
                    "doc_id": r.chunk.doc_id,
                    "score": r.score,
                    "content": r.chunk.content[:200] + "..." if len(r.chunk.content) > 200 else r.chunk.content,
                    "is_positive": r.chunk.doc_id in pos_doc_ids,
                }
                for r in results
            ]
        except Exception as e:
            retrieved = []

        return {
            "query_id": query_id,
            "query": query_text,
            "positive_doc_ids": pos_doc_ids,
            "positive_docs": positive_docs,
            "retrieved_results": retrieved,
            "recall": len([r for r in retrieved if r["is_positive"]]) / len(pos_doc_ids) if pos_doc_ids else 0,
        }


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


def _list_doc_ids(rag: RAGClient) -> set[str]:
    doc_ids: set[str] = set()
    page = 1
    page_size = 1000
    while True:
        result = rag.meta_store.list_docs(page=page, page_size=page_size)
        docs = result["docs"]
        doc_ids.update(d["doc_id"] for d in docs)
        if page >= result.get("total_pages", 0) or not docs:
            break
        page += 1
    return doc_ids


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
