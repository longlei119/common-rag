"""SQLite 文档元数据存储。

设计文档 §4 第 108 行：stores/meta/ SQLite/PostgreSQL，存文档元数据、版本、ACL。
用标准库 sqlite3，无外部依赖。InMemoryVectorStore 不存文档级元数据，
此 MetaStore 补齐"文档列表 / 分块详情 / 增量版本"所需的持久化层。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any

from standard_rag.core.types import Chunk, Document


class SQLiteMetaStore:
    """文档与 chunk 元数据的 SQLite 持久化。线程安全（每线程连接）。"""

    def __init__(self, path: str = ":memory:") -> None:
        self._path = path
        self._local = threading.local()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self._path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def _init_db(self) -> None:
        conn = self._conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                doc_name TEXT,
                source TEXT,
                mime TEXT,
                hash TEXT,
                version INTEGER DEFAULT 1,
                access_groups TEXT,
                meta TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                content TEXT,
                tokens INTEGER DEFAULT 0,
                parent_chunk_id TEXT,
                section TEXT,
                access_groups TEXT,
                meta TEXT,
                is_table INTEGER DEFAULT 0,
                FOREIGN KEY (doc_id) REFERENCES docs(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks(tenant_id);
            CREATE INDEX IF NOT EXISTS idx_docs_tenant ON docs(tenant_id);
            """
        )
        # 兼容旧数据库：如果缺少 doc_name 列，自动添加
        try:
            conn.execute("ALTER TABLE docs ADD COLUMN doc_name TEXT")
        except sqlite3.OperationalError:
            pass  # 列已存在
        # 评估结果表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                benchmark TEXT NOT NULL,
                num_samples INTEGER NOT NULL,
                recall_at_5 REAL NOT NULL,
                recall_at_10 REAL NOT NULL,
                ndcg_at_10 REAL NOT NULL,
                mrr_at_10 REAL NOT NULL,
                latency_p50_ms REAL NOT NULL,
                latency_p95_ms REAL NOT NULL,
                per_sample TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_benchmark ON eval_results(benchmark)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_created ON eval_results(created_at DESC)")
        conn.commit()

    # ---- 文档 ----
    def upsert_doc(self, doc: Document) -> None:
        conn = self._conn()
        doc_name = doc.meta.get("doc_name") or doc.meta.get("title") or doc.doc_id[:20]
        conn.execute(
            """
            INSERT INTO docs (doc_id, tenant_id, doc_name, source, mime, access_groups, meta)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                tenant_id=excluded.tenant_id,
                doc_name=excluded.doc_name,
                source=excluded.source,
                mime=excluded.mime,
                access_groups=excluded.access_groups,
                meta=excluded.meta,
                updated_at=CURRENT_TIMESTAMP
            """,
            (
                doc.doc_id, doc.tenant_id, doc_name, doc.source, doc.mime,
                json.dumps(doc.access_groups, ensure_ascii=False),
                json.dumps(doc.meta, ensure_ascii=False),
            ),
        )
        conn.commit()

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        row = self._conn().execute(
            "SELECT * FROM docs WHERE doc_id=?", (doc_id,)
        ).fetchone()
        return _row_to_doc(row) if row else None

    def list_docs(self, tenant_id: str | None = None, page: int = 1, page_size: int = 20) -> dict[str, Any]:
        """查询文档列表（分页）。

        Args:
            tenant_id: 租户 ID（可选）
            page: 页码，从 1 开始
            page_size: 每页数量

        Returns:
            {"docs": [...], "total": N, "page": 1, "page_size": 20, "total_pages": M}
        """
        conn = self._conn()
        offset = (page - 1) * page_size

        # 查询总数
        if tenant_id:
            count_row = conn.execute(
                "SELECT COUNT(*) AS n FROM docs WHERE tenant_id=?", (tenant_id,)
            ).fetchone()
        else:
            count_row = conn.execute("SELECT COUNT(*) AS n FROM docs").fetchone()
        total = count_row["n"] if count_row else 0

        # 查询列表
        if tenant_id:
            rows = conn.execute(
                "SELECT * FROM docs WHERE tenant_id=? ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (tenant_id, page_size, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM docs ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (page_size, offset),
            ).fetchall()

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
        cur = conn.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))
        conn.commit()
        return cur.rowcount

    # ---- chunk ----
    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        conn = self._conn()
        for c in chunks:
            conn.execute(
                """
                INSERT INTO chunks (chunk_id, doc_id, tenant_id, content, tokens,
                    parent_chunk_id, section, access_groups, meta, is_table)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    content=excluded.content, tokens=excluded.tokens,
                    parent_chunk_id=excluded.parent_chunk_id, section=excluded.section,
                    access_groups=excluded.access_groups, meta=excluded.meta,
                    is_table=excluded.is_table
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
        rows = self._conn().execute(
            "SELECT * FROM chunks WHERE doc_id=? ORDER BY chunk_id", (doc_id,)
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def list_chunks_batch(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """分批获取所有 chunks（用于启动时加载到 BM25）。"""
        rows = self._conn().execute(
            "SELECT chunk_id, doc_id, tenant_id, content, section, meta FROM chunks ORDER BY chunk_id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def count_chunks(self, doc_id: str) -> int:
        row = self._conn().execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE doc_id=?", (doc_id,)
        ).fetchone()
        return row["n"] if row else 0

    # ---- 评估结果 ----
    def save_eval_result(self, benchmark: str, report: dict) -> int:
        """保存评估结果，返回自增 ID（版本号）。"""
        conn = self._conn()
        cur = conn.execute(
            """
            INSERT INTO eval_results (benchmark, num_samples, recall_at_5, recall_at_10,
                ndcg_at_10, mrr_at_10, latency_p50_ms, latency_p95_ms, per_sample)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        return cur.lastrowid

    def get_latest_eval_result(self, benchmark: str | None = None) -> dict[str, Any] | None:
        """获取最近的评估结果。"""
        conn = self._conn()
        if benchmark:
            row = conn.execute(
                "SELECT * FROM eval_results WHERE benchmark=? ORDER BY created_at DESC LIMIT 1",
                (benchmark,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM eval_results ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        return _row_to_eval(row) if row else None

    def list_eval_results(self, benchmark: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """列出评估历史记录。"""
        conn = self._conn()
        if benchmark:
            rows = conn.execute(
                "SELECT id, benchmark, num_samples, recall_at_5, recall_at_10, ndcg_at_10, "
                "mrr_at_10, latency_p50_ms, latency_p95_ms, created_at "
                "FROM eval_results WHERE benchmark=? ORDER BY created_at DESC LIMIT ?",
                (benchmark, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, benchmark, num_samples, recall_at_5, recall_at_10, ndcg_at_10, "
                "mrr_at_10, latency_p50_ms, latency_p95_ms, created_at "
                "FROM eval_results ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_eval_summary(r) for r in rows]


def _row_to_doc(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "doc_id": row["doc_id"],
        "tenant_id": row["tenant_id"],
        "doc_name": row["doc_name"] if "doc_name" in row.keys() else None,
        "source": row["source"],
        "mime": row["mime"],
        "hash": row["hash"],
        "version": row["version"],
        "access_groups": json.loads(row["access_groups"] or "[]"),
        "meta": json.loads(row["meta"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_chunk(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "tenant_id": row["tenant_id"],
        "content": row["content"],
        "tokens": row["tokens"],
        "parent_chunk_id": row["parent_chunk_id"],
        "section": row["section"],
        "access_groups": json.loads(row["access_groups"] or "[]"),
        "meta": json.loads(row["meta"] or "{}"),
        "is_table": bool(row["is_table"]),
    }


def _row_to_eval(row: sqlite3.Row) -> dict[str, Any]:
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
        "per_sample": json.loads(row["per_sample"] or "[]"),
        "created_at": row["created_at"],
    }


def _row_to_eval_summary(row: sqlite3.Row) -> dict[str, Any]:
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
        "created_at": row["created_at"],
    }
