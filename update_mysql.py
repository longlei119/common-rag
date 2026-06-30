
content = '''"""MySQL 文档元数据存储。

支持 MySQL 数据库，用于文件入库和文档管理。
"""

from __future__ import annotations

import json
import threading
from typing import Any

from standard_rag.core.types import Chunk, Document

try:
    import pymysql
except ImportError:
    pymysql = None


class MySQLMetaStore:
    """文档与 chunk 元数据的 MySQL 持久化。线程安全（连接池）。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 3306,
        user: str = "root",
        password: str = "root",
        database: str = "standard_rag",
    ) -> None:
        if pymysql is None:
            raise ImportError("MySQLMetaStore 需要 pymysql，请安装：pip install pymysql")
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._database = database
        self._local = threading.local()
        self._init_db()

    def _conn(self):
        """获取线程本地连接。"""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = pymysql.connect(
                host=self._host,
                port=self._port,
                user=self._user,
                password=self._password,
                database=self._database,
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
                autocommit=False,
            )
        return self._local.conn

    def _init_db(self) -> None:
        """初始化数据库表结构。"""
        conn = self._conn()
        cursor = conn.cursor()

        # 文档表
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id VARCHAR(64) PRIMARY KEY,
                tenant_id VARCHAR(64) NOT NULL,
                doc_name VARCHAR(255),
                source VARCHAR(500),
                mime VARCHAR(64),
                hash VARCHAR(64),
                version INT DEFAULT 1,
                access_groups TEXT,
                meta TEXT,
                chunking_strategy VARCHAR(128),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_docs_tenant (tenant_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # 分块表
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR(64) PRIMARY KEY,
                doc_id VARCHAR(64) NOT NULL,
                tenant_id VARCHAR(64) NOT NULL,
                content TEXT,
                tokens INT DEFAULT 0,
                parent_chunk_id VARCHAR(64),
                section VARCHAR(255),
                access_groups TEXT,
                meta TEXT,
                is_table TINYINT DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_chunks_doc (doc_id),
                INDEX idx_chunks_tenant (tenant_id),
                FOREIGN KEY (doc_id) REFERENCES docs(doc_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # 评估结果表
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_results (
                id INT AUTO_INCREMENT PRIMARY KEY,
                benchmark VARCHAR(64) NOT NULL,
                num_samples INT NOT NULL,
                recall_at_5 DOUBLE NOT NULL,
                recall_at_10 DOUBLE NOT NULL,
                ndcg_at_10 DOUBLE NOT NULL,
                mrr_at_10 DOUBLE NOT NULL,
                latency_p50_ms DOUBLE NOT NULL,
                latency_p95_ms DOUBLE NOT NULL,
                per_sample TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_eval_benchmark (benchmark),
                INDEX idx_eval_created (created_at DESC)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # 文件入库任务表
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS file_import_task (
                id INT AUTO_INCREMENT PRIMARY KEY,
                task_name VARCHAR(255) NOT NULL,
                scan_path VARCHAR(500) NOT NULL,
                collection_name VARCHAR(100) NOT NULL,
                vector_dimension INT DEFAULT 512,
                chunk_size INT DEFAULT 800,
                chunk_overlap INT DEFAULT 100,
                index_type VARCHAR(50) DEFAULT 'IVF_FLAT',
                status VARCHAR(20) DEFAULT 'PENDING',
                total_files INT DEFAULT 0,
                processed_files INT DEFAULT 0,
                total_chunks INT DEFAULT 0,
                error_message TEXT,
                deleted TINYINT DEFAULT 0,
                start_time TIMESTAMP NULL,
                end_time TIMESTAMP NULL,
                duration_ms BIGINT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_task_status (status)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='文件入库任务表'
            """
        )

        # 文件入库记录表
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS file_import_record (
                id INT AUTO_INCREMENT PRIMARY KEY,
                task_id INT NOT NULL,
                file_path VARCHAR(500) NOT NULL,
                file_name VARCHAR(255) NOT NULL,
                file_type VARCHAR(50) NOT NULL,
                file_size BIGINT NOT NULL,
                file_hash VARCHAR(64),
                status VARCHAR(20) DEFAULT 'PENDING',
                chunk_count INT DEFAULT 0,
                error_message TEXT,
                deleted TINYINT DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_record_task (task_id),
                INDEX idx_record_status (status),
                INDEX idx_record_type (file_type),
                FOREIGN KEY (task_id) REFERENCES file_import_task(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='文件入库记录表'
            """
        )

        # 迁移：为现有表添加新列
        self._migrate_columns(cursor)

        conn.commit()

    def _migrate_columns(self, cursor) -> None:
        """迁移：为现有表添加缺失的列。"""
        # 检查并添加 chunking_strategy 列到 docs 表
        try:
            cursor.execute("SELECT chunking_strategy FROM docs LIMIT 1")
        except pymysql.Error:
            try:
                cursor.execute("ALTER TABLE docs ADD COLUMN chunking_strategy VARCHAR(128) AFTER meta")
            except pymysql.Error:
                pass

        # 检查并添加 start_time, end_time, duration_ms 列到 file_import_task 表
        try:
            cursor.execute("SELECT start_time FROM file_import_task LIMIT 1")
        except pymysql.Error:
            try:
                cursor.execute("ALTER TABLE file_import_task ADD COLUMN start_time TIMESTAMP NULL AFTER deleted")
            except pymysql.Error:
                pass

        try:
            cursor.execute("SELECT end_time FROM file_import_task LIMIT 1")
        except pymysql.Error:
            try:
                cursor.execute("ALTER TABLE file_import_task ADD COLUMN end_time TIMESTAMP NULL AFTER start_time")
            except pymysql.Error:
                pass

        try:
            cursor.execute("SELECT duration_ms FROM file_import_task LIMIT 1")
        except pymysql.Error:
            try:
                cursor.execute("ALTER TABLE file_import_task ADD COLUMN duration_ms BIGINT AFTER end_time")
            except pymysql.Error:
                pass

    # ---- 文档 ----
    def upsert_doc(self, doc: Document) -> None:
        conn = self._conn()
        cursor = conn.cursor()
        doc_name = doc.meta.get("doc_name") or doc.meta.get("title") or doc.doc_id[:20]
        chunking_strategy = doc.meta.get("chunking_strategy")
        cursor.execute(
            """
            INSERT INTO docs (doc_id, tenant_id, doc_name, source, mime, access_groups, meta, chunking_strategy)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                tenant_id=VALUES(tenant_id),
                doc_name=VALUES(doc_name),
                source=VALUES(source),
                mime=VALUES(mime),
                access_groups=VALUES(access_groups),
                meta=VALUES(meta),
                chunking_strategy=VALUES(chunking_strategy),
                updated_at=CURRENT_TIMESTAMP
            """,
            (
                doc.doc_id, doc.tenant_id, doc_name, doc.source, doc.mime,
                json.dumps(doc.access_groups, ensure_ascii=False),
                json.dumps(doc.meta, ensure_ascii=False),
                chunking_strategy,
            ),
        )
        conn.commit()

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        cursor = self._conn().cursor()
        cursor.execute("SELECT * FROM docs WHERE doc_id=%s", (doc_id,))
        row = cursor.fetchone()
        return _row_to_doc(row) if row else None

    def list_docs(
        self,
        tenant_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
        keyword: str | None = None,
        file_type: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        conn = self._conn()
        cursor = conn.cursor()
        offset = (page - 1) * page_size

        # 构建查询条件
        where_clauses = []
        params = []

        if tenant_id:
            where_clauses.append("tenant_id=%s")
            params.append(tenant_id)

        if keyword:
            where_clauses.append("(doc_name LIKE %s OR source LIKE %s)")
            params.extend([f"%{keyword}%", f"%{keyword}%"])

        if file_type:
            where_clauses.append("mime LIKE %s")
            params.append(f"%{file_type}")

        if start_date:
            where_clauses.append("updated_at >= %s")
            params.append(start_date)

        if end_date:
            where_clauses.append("updated_at <= %s")
            params.append(end_date + " 23:59:59")

        where_sql = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""

        # 查询总数
        cursor.execute(f"SELECT COUNT(*) AS n FROM docs {where_sql}", params)
        count_row = cursor.fetchone()
        total = count_row["n"] if count_row else 0

        # 查询列表
        list_params = params + [page_size, offset]
        cursor.execute(
            f"SELECT * FROM docs {where_sql} ORDER BY updated_at DESC LIMIT %s OFFSET %s",
            list_params,
        )
        rows = cursor.fetchall()

        total_pages = (total + page_size - 1) // page_size if page_size > 0 else 0
        return {
            "docs": [_row_to_doc(r) for r in rows],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def delete_doc(self, doc_id: str) -> int:
        conn = self._conn()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM docs WHERE doc_id=%s", (doc_id,))
        conn.commit()
        return cursor.rowcount

    # ---- chunk ----
    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        conn = self._conn()
        cursor = conn.cursor()
        for c in chunks:
            cursor.execute(
                """
                INSERT INTO chunks (chunk_id, doc_id, tenant_id, content, tokens,
                    parent_chunk_id, section, access_groups, meta, is_table)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    content=VALUES(content), tokens=VALUES(tokens),
                    parent_chunk_id=VALUES(parent_chunk_id), section=VALUES(section),
                    access_groups=VALUES(access_groups), meta=VALUES(meta),
                    is_table=VALUES(is_table)
                """,
                (
                    c.chunk_id, c.doc_id, c.tenant_id, c.content, c.tokens,
                    c.parent_chunk_id, c.section,
                    json.dumps(c.access_groups, ensure_ascii=False),
                    json.dumps(c.meta, ensure_ascii=False),
                    int(c.is_table),
                ),
            )
        conn.commit()

    def list_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        cursor = self._conn().cursor()
        cursor.execute("SELECT * FROM chunks WHERE doc_id=%s ORDER BY chunk_id", (doc_id,))
        rows = cursor.fetchall()
        return [_row_to_chunk(r) for r in rows]

    def list_chunks_batch(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """分批获取所有 chunks（用于启动时加载到 BM25）。"""
        cursor = self._conn().cursor()
        cursor.execute(
            "SELECT chunk_id, doc_id, tenant_id, content, section, meta FROM chunks ORDER BY chunk_id LIMIT %s OFFSET %s",
            (limit, offset),
        )
        rows = cursor.fetchall()
        return [_row_to_chunk(r) for r in rows]

    def count_chunks(self, doc_id: str) -> int:
        cursor = self._conn().cursor()
        cursor.execute("SELECT COUNT(*) AS n FROM chunks WHERE doc_id=%s", (doc_id,))
        row = cursor.fetchone()
        return row["n"] if row else 0

    # ---- 评估结果 ----
    def save_eval_result(self, benchmark: str, report: dict) -> int:
        conn = self._conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO eval_results (benchmark, num_samples, recall_at_5, recall_at_10,
                ndcg_at_10, mrr_at_10, latency_p50_ms, latency_p95_ms, per_sample)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                benchmark,
                report["num_samples"],
                report["recall_at_5"],
                report["recall_at_10"],
                report["ndcg_at_10"],
                report["mrr_at_10"],
                report["latency_p50_ms"],
                report["latency_p95_ms"],
                json.dumps(report.get("per_sample", []), ensure_ascii=False),
            ),
        )
        conn.commit()
        return cursor.lastrowid

    def get_latest_eval_result(self, benchmark: str | None = None) -> dict[str, Any] | None:
        cursor = self._conn().cursor()
        if benchmark:
            cursor.execute(
                "SELECT * FROM eval_results WHERE benchmark=%s ORDER BY created_at DESC LIMIT 1",
                (benchmark,),
            )
        else:
            cursor.execute("SELECT * FROM eval_results ORDER BY created_at DESC LIMIT 1")
        row = cursor.fetchone()
        return _row_to_eval(row) if row else None

    def list_eval_results(self, benchmark: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        cursor = self._conn().cursor()
        if benchmark:
            cursor.execute(
                "SELECT id, benchmark, num_samples, recall_at_5, recall_at_10, ndcg_at_10, "
                "mrr_at_10, latency_p50_ms, latency_p95_ms, created_at "
                "FROM eval_results WHERE benchmark=%s ORDER BY created_at DESC LIMIT %s",
                (benchmark, limit),
            )
        else:
            cursor.execute(
                "SELECT id, benchmark, num_samples, recall_at_5, recall_at_10, ndcg_at_10, "
                "mrr_at_10, latency_p50_ms, latency_p95_ms, created_at "
                "FROM eval_results ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
        rows = cursor.fetchall()
        return [_row_to_eval_summary(r) for r in rows]

    # ---- 文件入库任务 ----
    def create_import_task(self, task_data: dict) -> int:
        """创建文件入库任务，返回任务 ID。"""
        conn = self._conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO file_import_task (task_name, scan_path, collection_name,
                vector_dimension, chunk_size, chunk_overlap, index_type, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'PENDING')
            """,
            (
                task_data["task_name"],
                task_data["scan_path"],
                task_data["collection_name"],
                task_data.get("vector_dimension", 512),
                task_data.get("chunk_size", 800),
                task_data.get("chunk_overlap", 100),
                task_data.get("index_type", "IVF_FLAT"),
            ),
        )
        conn.commit()
        return cursor.lastrowid

    def get_import_task(self, task_id: int) -> dict[str, Any] | None:
        cursor = self._conn().cursor()
        cursor.execute("SELECT * FROM file_import_task WHERE id=%s AND deleted=0", (task_id,))
        row = cursor.fetchone()
        return row if row else None

    def list_import_tasks(self) -> list[dict[str, Any]]:
        cursor = self._conn().cursor()
        cursor.execute("SELECT * FROM file_import_task WHERE deleted=0 ORDER BY created_at DESC")
        return cursor.fetchall()

    def update_import_task(self, task_id: int, updates: dict) -> None:
        """更新任务状态或进度。"""
        conn = self._conn()
        cursor = conn.cursor()
        fields = []
        values = []
        for k, v in updates.items():
            fields.append(f"{k}=%s")
            values.append(v)
        values.append(task_id)
        cursor.execute(
            f"UPDATE file_import_task SET {', '.join(fields)} WHERE id=%s",
            values,
        )
        conn.commit()

    def delete_import_task(self, task_id: int) -> int:
        """软删除任务。"""
        conn = self._conn()
        cursor = conn.cursor()
        cursor.execute("UPDATE file_import_task SET deleted=1 WHERE id=%s", (task_id,))
        conn.commit()
        return cursor.rowcount

    # ---- 文件入库记录 ----
    def create_import_record(self, record_data: dict) -> int:
        """创建文件入库记录，返回记录 ID。"""
        conn = self._conn()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO file_import_record (task_id, file_path, file_name, file_type,
                file_size, file_hash, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'PENDING')
            """,
            (
                record_data["task_id"],
                record_data["file_path"],
                record_data["file_name"],
                record_data["file_type"],
                record_data["file_size"],
                record_data.get("file_hash"),
            ),
        )
        conn.commit()
        return cursor.lastrowid

    def list_import_records(self, task_id: int, page: int = 1, page_size: int = 20,
                            keyword: str | None = None, file_type: str | None = None) -> dict[str, Any]:
        """列出任务的文件记录（分页）。"""
        conn = self._conn()
        cursor = conn.cursor()
        offset = (page - 1) * page_size

        # 构建查询条件
        where_clauses = ["task_id=%s", "deleted=0"]
        params = [task_id]
        if keyword:
            where_clauses.append("file_name LIKE %s")
            params.append(f"%{keyword}%")
        if file_type:
            where_clauses.append("file_type=%s")
            params.append(file_type)

        where_sql = " AND ".join(where_clauses)

        # 查询总数
        cursor.execute(f"SELECT COUNT(*) AS n FROM file_import_record WHERE {where_sql}", params)
        total = cursor.fetchone()["n"]

        # 查询列表
        params.extend([page_size, offset])
        cursor.execute(
            f"SELECT * FROM file_import_record WHERE {where_sql} ORDER BY created_at DESC LIMIT %s OFFSET %s",
            params,
        )
        rows = cursor.fetchall()

        return {
            "records": rows,
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    def update_import_record(self, record_id: int, updates: dict) -> None:
        """更新记录状态。"""
        conn = self._conn()
        cursor = conn.cursor()
        fields = []
        values = []
        for k, v in updates.items():
            fields.append(f"{k}=%s")
            values.append(v)
        values.append(record_id)
        cursor.execute(
            f"UPDATE file_import_record SET {', '.join(fields)} WHERE id=%s",
            values,
        )
        conn.commit()

    def count_by_file_path(self, file_path: str) -> int:
        """检查文件是否已入库（去重）。"""
        cursor = self._conn().cursor()
        cursor.execute("SELECT COUNT(*) AS n FROM docs WHERE source=%s", (file_path,))
        return cursor.fetchone()["n"]


def _row_to_doc(row: dict) -> dict[str, Any]:
    return {
        "doc_id": row["doc_id"],
        "tenant_id": row["tenant_id"],
        "doc_name": row.get("doc_name"),
        "source": row["source"],
        "mime": row.get("mime"),
        "hash": row.get("hash"),
        "version": row.get("version", 1),
        "access_groups": json.loads(row.get("access_groups") or "[]"),
        "meta": json.loads(row.get("meta") or "{}"),
        "chunking_strategy": row.get("chunking_strategy"),
        "created_at": str(row["created_at"]) if row.get("created_at") else None,
        "updated_at": str(row["updated_at"]) if row.get("updated_at") else None,
    }


def _row_to_chunk(row: dict) -> dict[str, Any]:
    return {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "tenant_id": row["tenant_id"],
        "content": row["content"],
        "tokens": row.get("tokens", 0),
        "parent_chunk_id": row.get("parent_chunk_id"),
        "section": row.get("section"),
        "access_groups": json.loads(row.get("access_groups") or "[]"),
        "meta": json.loads(row.get("meta") or "{}"),
        "is_table": bool(row.get("is_table", 0)),
    }


def _row_to_eval(row: dict) -> dict[str, Any]:
    return {
        "id": row["id"],
        "benchmark": row["benchmark"],
        "num_samples": row["num_samples"],
        "recall_at_5": row["recall_at_5"],
        "recall_at_10": row["recall_at_10"],
        "ndcg_at_10": row["ndcg_at_10"],
        "mrr_at_10": row["mrr_at_10"],
        "latency_p50_ms": row["latency_p50_ms"],
        "latency_p95_ms": row["latency_p95_ms"],
        "per_sample": json.loads(row.get("per_sample") or "[]"),
        "created_at": str(row["created_at"]) if row.get("created_at") else None,
    }


def _row_to_eval_summary(row: dict) -> dict[str, Any]:
    return {
        "id": row["id"],
        "benchmark": row["benchmark"],
        "num_samples": row["num_samples"],
        "recall_at_5": row["recall_at_5"],
        "recall_at_10": row["recall_at_10"],
        "ndcg_at_10": row["ndcg_at_10"],
        "mrr_at_10": row["mrr_at_10"],
        "latency_p50_ms": row["latency_p50_ms"],
        "latency_p95_ms": row["latency_p95_ms"],
        "created_at": str(row["created_at"]) if row.get("created_at") else None,
    }
'''

with open('standard_rag/stores/meta/mysql.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('mysql.py updated')
