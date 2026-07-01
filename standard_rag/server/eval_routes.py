"""简化的评估路由。

数据统一放在 benchmark_test_data/ 目录下。
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from standard_rag.core.types import Document
from standard_rag.evaluate.benchmark_loader import (
    BENCHMARK_DATA_DIR,
    list_available_benchmarks,
    load_benchmark_data,
)
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.evaluate.runner import EvalRunner
from standard_rag.sdk import RAGClient


# 后台导入任务
_IMPORT_TASKS: dict[str, dict[str, Any]] = {}
_IMPORT_LOCK = threading.Lock()


def register_eval_routes(app: FastAPI, rag: RAGClient) -> None:
    """注册评估相关的路由。"""

    @app.delete("/admin/benchmarks/{name}/clear")
    def clear_benchmark(name: str):
        """清理指定测试集的数据（MySQL + 向量库）。"""
        tenant_id = name

        # 1. 删除 MySQL 元数据
        deleted_docs = rag.meta_store.clear_tenant(tenant_id)

        # 2. 删除向量库数据
        collection_name = rag.settings.vector_store.collection_prefix + tenant_id
        try:
            rag.vector_store.drop_collection(collection_name)
        except Exception as e:
            # 向量库可能没有这个集合，忽略错误
            pass

        return {"deleted_docs": deleted_docs, "collection": collection_name}

    @app.get("/admin/benchmarks")
    def list_benchmarks():
        """列出所有可用的测试集。"""
        benchmarks = list_available_benchmarks()
        result = []
        for b in benchmarks:
            # 检查是否已加载到向量库
            tenant_id = b["name"]
            docs = rag.meta_store.list_docs(tenant_id=tenant_id, page=1, page_size=1)
            loaded_docs = docs.get("total", 0)
            # 判断是否完全加载（文档数匹配）
            fully_loaded = loaded_docs >= b["doc_count"]

            # 检查是否有正在进行的加载任务
            loading_task = None
            with _IMPORT_LOCK:
                for task_id, task in _IMPORT_TASKS.items():
                    if task.get("benchmark") == b["name"] and task.get("status") in ["queued", "running"]:
                        loading_task = {
                            "task_id": task_id,
                            "status": task["status"],
                            "processed": task.get("processed", 0),
                            "total": task.get("total", 0),
                        }
                        break

            result.append({
                "name": b["name"],
                "doc_count": b["doc_count"],
                "query_count": b["query_count"],
                "loaded": fully_loaded,
                "loaded_docs": loaded_docs,
                "loading_task": loading_task,
            })
        return {"benchmarks": result}

    @app.post("/admin/benchmarks/{name}/load")
    def load_benchmark(name: str, limit: int | None = None):
        """将测试集数据加载到向量库和 MySQL。

        Args:
            name: 测试集名称，如 "dureader_5k"
            limit: 限制加载的文档数量（可选）
        """
        benchmark_dir = BENCHMARK_DATA_DIR / name
        if not benchmark_dir.exists():
            raise HTTPException(status_code=404, detail=f"测试集 '{name}' 不存在")

        # 创建后台任务
        task_id = uuid.uuid4().hex
        task = {
            "task_id": task_id,
            "benchmark": name,
            "status": "queued",
            "total": 0,
            "processed": 0,
            "imported": 0,
            "failed": 0,
            "created_at": time.time(),
        }
        with _IMPORT_LOCK:
            _IMPORT_TASKS[task_id] = task

        # 启动后台线程
        thread = threading.Thread(
            target=_run_import_task,
            kwargs={
                "task_id": task_id,
                "rag": rag,
                "benchmark": name,
                "limit": limit,
            },
            daemon=True,
        )
        thread.start()

        return {"task_id": task_id, "benchmark": name}

    @app.get("/admin/benchmarks/load/status/{task_id}")
    def get_load_status(task_id: str):
        """查询加载任务状态。"""
        with _IMPORT_LOCK:
            task = _IMPORT_TASKS.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"任务 '{task_id}' 不存在")
        return task

    @app.get("/admin/eval")
    def run_eval(name: str, top_k: int = 10):
        """运行检索评估。

        Args:
            name: 测试集名称
            top_k: 检索 top_k
        """
        # 1. 加载测试数据
        try:
            corpus, queries, qrels = load_benchmark_data(name)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))

        # 2. 检查向量库是否有数据
        tenant_id = name  # 使用测试集名称作为 tenant_id
        docs = rag.meta_store.list_docs(tenant_id=tenant_id, page=1, page_size=1)
        if docs.get("total", 0) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"测试集 '{name}' 尚未加载到向量库，请先点击「加载数据」"
            )

        # 3. 构建评估样本
        samples = [
            GoldenSample(query_id=qid, query=q, positive_doc_ids=qrels[qid])
            for qid, q in queries.items()
            if qrels.get(qid)
        ]

        if not samples:
            raise HTTPException(
                status_code=400,
                detail=f"测试集 '{name}' 没有有效的评估样本"
            )

        # 4. 运行评估
        runner = EvalRunner(
            retriever=rag.retriever,
            samples=samples,
            top_k=top_k,
            tenant_id=tenant_id,
        )
        report = runner.run()
        result = report.to_dict()
        result["benchmark"] = name
        result["tenant_id"] = tenant_id

        # 5. 保存结果
        eval_id = rag.meta_store.save_eval_result(name, result)
        result["id"] = eval_id

        return result

    @app.get("/admin/eval/history")
    def eval_history(benchmark: str | None = None, limit: int = 20):
        """查看评估历史。"""
        results = rag.meta_store.list_eval_results(benchmark=benchmark, limit=limit)
        return {"results": results, "total": len(results)}

    @app.get("/admin/eval/latest")
    def eval_latest(benchmark: str | None = None):
        """查看最新评估结果。"""
        result = rag.meta_store.get_latest_eval_result(benchmark=benchmark)
        if result is None:
            raise HTTPException(status_code=404, detail="暂无评估记录")
        return result


def _run_import_task(
    *,
    task_id: str,
    rag: RAGClient,
    benchmark: str,
    limit: int | None,
) -> None:
    """后台运行导入任务。"""
    started = time.time()
    tenant_id = benchmark

    def update_task(**kwargs):
        with _IMPORT_LOCK:
            task = _IMPORT_TASKS.get(task_id)
            if task:
                task.update(kwargs)
                task["updated_at"] = time.time()

    try:
        update_task(status="running", message="加载数据中...")

        # 加载 corpus
        corpus, _, _ = load_benchmark_data(benchmark)
        items = list(corpus.items())
        if limit:
            items = items[:limit]

        total = len(items)
        update_task(total=total)

        imported = 0
        failed = 0

        for i, (doc_id, text) in enumerate(items):
            try:
                rag.ingest_pipeline.ingest_document(Document(
                    doc_id=doc_id,
                    source=f"benchmark://{benchmark}/{doc_id}",
                    mime="text/plain",
                    content=text,
                    tenant_id=tenant_id,
                    meta={"benchmark": benchmark},
                ))
                imported += 1
            except Exception as e:
                failed += 1

            # 每 100 个更新一次进度
            if (i + 1) % 100 == 0 or i + 1 == total:
                update_task(processed=i + 1, imported=imported, failed=failed)

        duration = round((time.time() - started) * 1000, 2)
        update_task(
            status="completed",
            imported=imported,
            failed=failed,
            duration_ms=duration,
            message="完成"
        )

    except Exception as e:
        update_task(status="failed", message=str(e))
