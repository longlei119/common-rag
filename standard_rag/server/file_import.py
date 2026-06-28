"""文件入库路由：批量扫描目录、解析文件、向量化入库。"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from standard_rag.core.types import Document
from standard_rag.sdk import RAGClient


class CreateTaskRequest(BaseModel):
    task_name: str
    scan_path: str
    collection_name: str | None = None  # 可选，默认使用 tenant.default
    vector_dimension: int = 512
    chunk_size: int = 800
    chunk_overlap: int = 100
    index_type: str = "IVF_FLAT"


def register_file_import_routes(app: FastAPI, rag: RAGClient) -> None:
    """注册文件入库 API 路由。"""

    # 任务进度缓存（内存）
    task_progress: dict[int, dict] = {}
    task_threads: dict[int, threading.Thread] = {}

    @app.post("/api/file-import/task")
    def create_task(req: CreateTaskRequest):
        """创建文件入库任务。"""
        # 检查扫描路径是否存在
        if not os.path.exists(req.scan_path):
            raise HTTPException(status_code=400, detail=f"扫描路径不存在: {req.scan_path}")

        # 如果未指定集合名称，使用默认租户
        collection_name = req.collection_name or rag.settings.tenant.default

        task_id = rag.meta_store.create_import_task({
            "task_name": req.task_name,
            "scan_path": req.scan_path,
            "collection_name": collection_name,
            "vector_dimension": req.vector_dimension,
            "chunk_size": req.chunk_size,
            "chunk_overlap": req.chunk_overlap,
            "index_type": req.index_type,
        })

        return {"success": True, "data": {"taskId": task_id}}

    @app.post("/api/file-import/task/{task_id}/start")
    def start_task(task_id: int):
        """启动文件入库任务。"""
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")

        if task["status"] not in ("PENDING", "PAUSED"):
            raise HTTPException(status_code=400, detail=f"任务状态为 {task['status']}, 无法启动")

        # 更新状态为 RUNNING
        rag.meta_store.update_import_task(task_id, {"status": "RUNNING"})

        # 异步执行入库
        def run_import():
            try:
                _run_import_task(rag, task_id, task, task_progress)
            except Exception as e:
                rag.meta_store.update_import_task(task_id, {
                    "status": "FAILED",
                    "error_message": str(e),
                })

        thread = threading.Thread(target=run_import, daemon=True)
        task_threads[task_id] = thread
        thread.start()

        return {"success": True, "message": "任务已启动"}

    @app.post("/api/file-import/task/{task_id}/pause")
    def pause_task(task_id: int):
        """暂停任务。"""
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")

        if task["status"] != "RUNNING":
            raise HTTPException(status_code=400, detail="只有运行中的任务可以暂停")

        rag.meta_store.update_import_task(task_id, {"status": "PAUSED"})
        return {"success": True, "message": "任务已暂停"}

    @app.post("/api/file-import/task/{task_id}/resume")
    def resume_task(task_id: int):
        """继续任务。"""
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")

        if task["status"] != "PAUSED":
            raise HTTPException(status_code=400, detail="只有暂停的任务可以继续")

        rag.meta_store.update_import_task(task_id, {"status": "RUNNING"})

        # 重新启动处理线程
        def run_import():
            try:
                _run_import_task(rag, task_id, task, task_progress)
            except Exception as e:
                rag.meta_store.update_import_task(task_id, {
                    "status": "FAILED",
                    "error_message": str(e),
                })

        thread = threading.Thread(target=run_import, daemon=True)
        task_threads[task_id] = thread
        thread.start()

        return {"success": True, "message": "任务已继续"}

    @app.get("/api/file-import/task/{task_id}/progress")
    def get_progress(task_id: int):
        """获取任务进度。"""
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")

        # 从缓存获取当前处理文件
        current_file = task_progress.get(task_id, {}).get("current_file")

        return {
            "success": True,
            "data": {
                "taskId": task_id,
                "status": task["status"],
                "totalFiles": task["total_files"],
                "processedFiles": task["processed_files"],
                "totalChunks": task["total_chunks"],
                "progressPercent": round(task["processed_files"] / max(task["total_files"], 1) * 100, 1),
                "currentFile": current_file,
                "errorMessage": task.get("error_message"),
            },
        }

    @app.get("/api/file-import/task/{task_id}/files")
    def list_files(task_id: int, page: int = 1, size: int = 10, keyword: str | None = None, fileType: str | None = None):
        """获取任务文件列表。"""
        result = rag.meta_store.list_import_records(task_id, page, size, keyword, fileType)
        return {
            "success": True,
            "data": result["records"],
            "total": result["total"],
            "page": page,
            "size": size,
        }

    @app.delete("/api/file-import/task/{task_id}")
    def delete_task(task_id: int):
        """删除任务（软删除）。"""
        n = rag.meta_store.delete_import_task(task_id)
        if n == 0:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"success": True, "message": "任务已删除"}

    @app.get("/api/file-import/tasks")
    def list_tasks():
        """获取所有任务列表。"""
        tasks = rag.meta_store.list_import_tasks()
        return {"success": True, "data": tasks}


def _run_import_task(rag: RAGClient, task_id: int, task: dict, task_progress: dict) -> None:
    """执行文件入库任务（后台线程）。"""
    scan_path = task["scan_path"]
    chunk_size = task["chunk_size"]
    chunk_overlap = task["chunk_overlap"]

    # 检查是否已有文件记录（resume 场景）
    result = rag.meta_store.list_import_records(task_id, page=1, page_size=1)
    has_records = result["total"] > 0

    if not has_records:
        # 首次运行：扫描文件并创建记录
        supported_extensions = {".pdf", ".doc", ".docx", ".html", ".htm", ".txt", ".md", ".json", ".csv", ".xml", ".rtf"}
        files = []
        for root, _, filenames in os.walk(scan_path):
            for filename in filenames:
                ext = Path(filename).suffix.lower()
                if ext in supported_extensions:
                    files.append(os.path.join(root, filename))

        # 更新总文件数
        rag.meta_store.update_import_task(task_id, {"total_files": len(files)})

        # 创建文件记录
        for file_path in files:
            file_name = Path(file_path).name
            file_type = Path(file_path).suffix.lower().lstrip(".")
            file_size = os.path.getsize(file_path)
            file_hash = _compute_file_hash(file_path)

            rag.meta_store.create_import_record({
                "task_id": task_id,
                "file_path": file_path,
                "file_name": file_name,
                "file_type": file_type,
                "file_size": file_size,
                "file_hash": file_hash,
            })

    # 获取当前进度（resume 场景）
    current_task = rag.meta_store.get_import_task(task_id)
    processed = current_task.get("processed_files", 0)
    total_chunks = current_task.get("total_chunks", 0)

    # 处理每个文件（跳过已处理的）
    result = rag.meta_store.list_import_records(task_id, page=1, page_size=1000)
    records = result["records"]

    for record in records:
        # 检查是否暂停
        current_task = rag.meta_store.get_import_task(task_id)
        if current_task["status"] == "PAUSED":
            return

        # 跳过已处理的文件
        if record["status"] in ("COMPLETED", "SKIPPED", "FAILED"):
            continue

        # 更新当前处理文件
        task_progress[task_id] = {"current_file": record["file_name"]}

        # 检查去重
        if rag.meta_store.count_by_file_path(record["file_path"]) > 0:
            rag.meta_store.update_import_record(record["id"], {
                "status": "SKIPPED",
                "error_message": "文件已在文档库中，跳过",
            })
            processed += 1
            rag.meta_store.update_import_task(task_id, {"processed_files": processed})
            continue

        # 解析文件
        rag.meta_store.update_import_record(record["id"], {"status": "PROCESSING"})
        try:
            content = _parse_file(record["file_path"], record["file_type"])
            if not content:
                rag.meta_store.update_import_record(record["id"], {
                    "status": "FAILED",
                    "error_message": "文件内容为空",
                })
                processed += 1
                rag.meta_store.update_import_task(task_id, {"processed_files": processed})
                continue

            # 分块
            chunks = _split_text(content, chunk_size, chunk_overlap)

            # 入库
            doc_id = record["file_hash"] or _generate_doc_id(record["file_path"])
            doc = Document(
                doc_id=doc_id,
                source=record["file_path"],
                mime=f"text/{record['file_type']}",
                content=content,
                tenant_id=task["collection_name"],
                meta={"task_id": task_id, "file_name": record["file_name"]},
            )

            # 灌入向量库（使用 ingest_pipeline）
            rag.ingest_pipeline.ingest_document(doc)

            rag.meta_store.update_import_record(record["id"], {
                "status": "COMPLETED",
                "chunk_count": len(chunks),
            })

            processed += 1
            total_chunks += len(chunks)
            rag.meta_store.update_import_task(task_id, {
                "processed_files": processed,
                "total_chunks": total_chunks,
            })

        except Exception as e:
            rag.meta_store.update_import_record(record["id"], {
                "status": "FAILED",
                "error_message": str(e),
            })
            processed += 1
            rag.meta_store.update_import_task(task_id, {"processed_files": processed})

    # 完成
    rag.meta_store.update_import_task(task_id, {"status": "COMPLETED"})
    task_progress[task_id] = {"current_file": None}


def _compute_file_hash(file_path: str) -> str:
    """计算文件 MD5 哈希。"""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _generate_doc_id(file_path: str) -> str:
    """生成文档 ID。"""
    return hashlib.md5(file_path.encode()).hexdigest()


def _parse_file(file_path: str, file_type: str) -> str | None:
    """解析文件内容。"""
    try:
        if file_type in ("txt", "md", "json", "csv", "xml", "rtf"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif file_type in ("html", "htm"):
            # HTML 需要提取纯文本，去除标签和 Base64 数据
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                html_content = f.read()
            # 使用 BeautifulSoup 提取文本
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(html_content, "html.parser")
                # 移除 script、style、svg 等非内容标签
                for tag in soup(["script", "style", "svg", "head", "meta", "link"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)
                # 过滤掉过长的无意义文本（如 Base64）
                lines = text.split("\n")
                filtered_lines = []
                for line in lines:
                    # 跳过过长的连续无空格文本（可能是 Base64）
                    if len(line) > 500 and " " not in line[:100]:
                        continue
                    filtered_lines.append(line)
                return "\n".join(filtered_lines)
            except ImportError:
                # 没有 BeautifulSoup，使用简单正则去除标签
                import re
                text = re.sub(r"<[^>]+>", "", html_content)
                # 移除 Base64 数据 URI
                text = re.sub(r"data:[^;]+;base64,[A-Za-z0-9+/=]+", "", text)
                return text.strip()
        elif file_type == "pdf":
            # PDF 解析需要额外依赖
            try:
                import pypdf
                reader = pypdf.PdfReader(file_path)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() or ""
                return text
            except ImportError:
                return None
        elif file_type in ("doc", "docx"):
            # Word 解析需要额外依赖
            try:
                from docx import Document as DocxDocument
                doc = DocxDocument(file_path)
                return "\n".join([p.text for p in doc.paragraphs])
            except ImportError:
                return None
        else:
            return None
    except Exception:
        return None


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """文本分块。"""
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        chunks.append(chunk)
        # 下一个分块的起始位置：当前结束位置减去重叠（但不超过当前起始位置）
        start = end - overlap if end < text_len and overlap < chunk_size else end

    return chunks