"""File import routes for scanning directories and ingesting files."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from standard_rag.chunkers.router import ChunkerRouter
from standard_rag.sdk import RAGClient


SUPPORTED_IMPORT_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".html", ".htm", ".txt", ".md", ".json", ".csv", ".xml", ".rtf",
}
IGNORED_IMPORT_DIRS = {"__MACOSX"}


class CreateTaskRequest(BaseModel):
    task_name: str
    scan_path: str
    collection_name: str | None = None
    vector_dimension: int = 512
    chunk_size: int = 800
    chunk_overlap: int = 100
    index_type: str = "IVF_FLAT"


def register_file_import_routes(app: FastAPI, rag: RAGClient) -> None:
    """Register file import API routes."""

    task_progress: dict[int, dict] = {}
    task_threads: dict[int, threading.Thread] = {}

    @app.post("/api/file-import/task")
    def create_task(req: CreateTaskRequest):
        if not os.path.exists(req.scan_path):
            raise HTTPException(status_code=400, detail=f"Scan path does not exist: {req.scan_path}")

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
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task does not exist")

        if task["status"] not in ("PENDING", "PAUSED"):
            raise HTTPException(status_code=400, detail=f"Task status is {task['status']}; cannot start")

        # Record start time
        rag.meta_store.update_import_task(task_id, {
            "status": "RUNNING",
            "start_time": time.strftime('%Y-%m-%d %H:%M:%S')
        })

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
        return {"success": True, "message": "Task started"}

    @app.post("/api/file-import/task/{task_id}/pause")
    def pause_task(task_id: int):
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task does not exist")

        if task["status"] != "RUNNING":
            raise HTTPException(status_code=400, detail="Only running tasks can be paused")

        rag.meta_store.update_import_task(task_id, {"status": "PAUSED"})
        return {"success": True, "message": "Task paused"}

    @app.post("/api/file-import/task/{task_id}/resume")
    def resume_task(task_id: int):
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task does not exist")

        if task["status"] != "PAUSED":
            raise HTTPException(status_code=400, detail="Only paused tasks can be resumed")

        rag.meta_store.update_import_task(task_id, {"status": "RUNNING"})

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
        return {"success": True, "message": "Task resumed"}

    @app.get("/api/file-import/task/{task_id}/progress")
    def get_progress(task_id: int):
        task = rag.meta_store.get_import_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task does not exist")

        current_file = task_progress.get(task_id, {}).get("current_file")
        start_time = task.get("start_time")
        end_time = task.get("end_time")
        duration_ms = task.get("duration_ms")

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
                "startTime": str(start_time) if start_time else None,
                "endTime": str(end_time) if end_time else None,
                "durationMs": duration_ms,
            },
        }

    @app.get("/api/file-import/task/{task_id}/files")
    def list_files(task_id: int, page: int = 1, size: int = 20, keyword: str | None = None, fileType: str | None = None):
        result = rag.meta_store.list_import_records(task_id, page, size, keyword, fileType)
        return {
            "success": True,
            "data": result["records"],
            "total": result["total"],
            "page": page,
            "size": size,
        }

    @app.get("/api/file-import/task/{task_id}/files/{record_id}/file")
    def get_import_file(task_id: int, record_id: int):
        record = rag.meta_store.get_import_record(task_id, record_id)
        if not record:
            raise HTTPException(status_code=404, detail="File record does not exist")
        path = Path(record.get("file_path") or "")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Original file does not exist or is not accessible")
        return FileResponse(
            path,
            filename=path.name,
            content_disposition_type="inline",
        )

    @app.delete("/api/file-import/task/{task_id}")
    def delete_task(task_id: int):
        n = rag.meta_store.delete_import_task(task_id)
        if n == 0:
            raise HTTPException(status_code=404, detail="Task does not exist")
        return {"success": True, "message": "Task deleted"}

    @app.get("/api/file-import/tasks")
    def list_tasks():
        tasks = rag.meta_store.list_import_tasks()
        return {"success": True, "data": tasks}


def _run_import_task(rag: RAGClient, task_id: int, task: dict, task_progress: dict) -> None:
    """Run a file import task in a background thread."""
    scan_path = task["scan_path"]
    chunk_size = task["chunk_size"]
    chunk_overlap = task["chunk_overlap"]

    # Get current task from DB to check for start_time
    current_task = rag.meta_store.get_import_task(task_id)
    start_time = current_task.get("start_time")

    # Record start time as timestamp if not already set
    start_ts = None
    if start_time:
        if isinstance(start_time, str):
            try:
                start_ts = time.mktime(time.strptime(start_time, '%Y-%m-%d %H:%M:%S'))
            except ValueError:
                start_ts = time.time()
        else:
            start_ts = time.time()
    else:
        start_ts = time.time()

    result = rag.meta_store.list_import_records(task_id, page=1, page_size=1)
    has_records = result["total"] > 0

    if not has_records:
        files = []
        for root, dirnames, filenames in os.walk(scan_path):
            dirnames[:] = [
                dirname for dirname in dirnames
                if not _is_hidden_or_metadata_name(dirname) and dirname not in IGNORED_IMPORT_DIRS
            ]
            for filename in filenames:
                file_path = os.path.join(root, filename)
                if _is_supported_import_file(file_path):
                    files.append(file_path)

        rag.meta_store.update_import_task(task_id, {"total_files": len(files)})
        for file_path in files:
            file_size = os.path.getsize(file_path)
            # Skip empty files
            if file_size == 0:
                continue
            rag.meta_store.create_import_record({
                "task_id": task_id,
                "file_path": file_path,
                "file_name": Path(file_path).name,
                "file_type": Path(file_path).suffix.lower().lstrip("."),
                "file_size": file_size,
                "file_hash": _compute_file_hash(file_path),
            })

    current_task = rag.meta_store.get_import_task(task_id)
    processed = current_task.get("processed_files", 0)
    total_chunks = current_task.get("total_chunks", 0)

    total_records = rag.meta_store.list_import_records(task_id, page=1, page_size=1)["total"]
    records = rag.meta_store.list_import_records(task_id, page=1, page_size=max(total_records, 1))["records"]

    for record in records:
        # Refresh task status before each file
        current_task = rag.meta_store.get_import_task(task_id)
        if current_task["status"] == "PAUSED":
            return
        if current_task["status"] != "RUNNING":
            return

        if record["status"] in ("COMPLETED", "SKIPPED", "FAILED"):
            continue

        task_progress[task_id] = {"current_file": record["file_name"]}

        # Skip empty files
        if record.get("file_size", 0) == 0:
            rag.meta_store.update_import_record(record["id"], {
                "status": "SKIPPED",
                "error_message": "File is empty",
            })
            processed += 1
            rag.meta_store.update_import_task(task_id, {"processed_files": processed})
            continue

        if rag.meta_store.count_by_file_path(record["file_path"]) > 0:
            rag.meta_store.update_import_record(record["id"], {
                "status": "SKIPPED",
                "error_message": "File is already in the document library; skipped",
            })
            processed += 1
            rag.meta_store.update_import_task(task_id, {"processed_files": processed})
            continue

        rag.meta_store.update_import_record(record["id"], {"status": "PROCESSING"})
        try:
            rag.ingest_pipeline.chunkers = ChunkerRouter(
                chunk_size=chunk_size,
                overlap=chunk_overlap,
            )
            res = rag.ingest(
                record["file_path"],
                tenant_id=task["collection_name"],
                meta={
                    "task_id": task_id,
                    "file_name": record["file_name"],
                    "doc_name": record["file_name"],
                    "file_hash": record["file_hash"],
                },
            )
            if res.chunk_count <= 0:
                raise ValueError("File parsed successfully but produced no chunks")

            rag.meta_store.update_import_record(record["id"], {
                "status": "COMPLETED",
                "chunk_count": res.chunk_count,
            })
            processed += 1
            total_chunks += res.chunk_count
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

    # Calculate duration and mark as completed
    end_ts = time.time()
    duration_ms = int((end_ts - start_ts) * 1000) if start_ts else None
    rag.meta_store.update_import_task(task_id, {
        "status": "COMPLETED",
        "end_time": time.strftime('%Y-%m-%d %H:%M:%S'),
        "duration_ms": duration_ms,
    })
    task_progress[task_id] = {"current_file": None}


def _compute_file_hash(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_supported_import_file(file_path: str) -> bool:
    path = Path(file_path)
    return (
        path.suffix.lower() in SUPPORTED_IMPORT_EXTENSIONS
        and not _is_hidden_or_metadata_name(path.name)
        and not any(part in IGNORED_IMPORT_DIRS for part in path.parts)
    )


def _is_hidden_or_metadata_name(name: str) -> bool:
    return name.startswith(".") or name.startswith("~$")


def _generate_doc_id(file_path: str) -> str:
    return hashlib.md5(file_path.encode()).hexdigest()


def _parse_file(file_path: str, file_type: str) -> str | None:
    """Compatibility helper: parse a file through the normal loader router."""
    try:
        from standard_rag.loaders.router import LoaderRouter

        loaded_doc = LoaderRouter().load(file_path, tenant_id="default")
        return loaded_doc.content if loaded_doc and loaded_doc.content else None
    except Exception:
        try:
            if file_type in ("txt", "md", "json", "csv", "xml", "rtf"):
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
        except Exception:
            pass
        return None


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Compatibility helper for older callers."""
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        start = end - overlap if end < text_len and overlap < chunk_size else end
    return chunks
