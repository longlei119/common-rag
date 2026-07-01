"""Milvus 向量库（生产级）。

设计文档 §3 决策表：Chroma 起步 / Milvus 生产。
依赖 pymilvus SDK，懒加载；未安装抛带安装提示的 ImportError。
需要独立运行的 Milvus 服务（docker compose 或 K8s）。

支持：
- cosine 相似度（IP + L2 归一化）
- tenant_id / doc_id / kb_id / access_groups 元数据过滤
- 按 doc_id 删除（expr 过滤）
- get_by_ids 批量取（语义缓存回填）
"""

from __future__ import annotations

import json
from typing import Any

from standard_rag.core.interfaces import VectorStore
from standard_rag.core.types import Chunk

# 模块级懒加载：pymilvus 未安装时模块仍可导入，仅 MilvusVectorStore 实例化时抛错
try:
    from pymilvus import MilvusClient as _MilvusClient  # type: ignore
    from pymilvus import DataType as _DataType  # type: ignore
    _PYMILVUS_AVAILABLE = True
except ImportError:
    _MilvusClient = None  # type: ignore
    _DataType = None  # type: ignore
    _PYMILVUS_AVAILABLE = False


class MilvusVectorStore(VectorStore):
    """Milvus 生产级向量库。

    :param uri: Milvus 连接地址，如 "localhost:19530" 或 Zilliz Cloud URI
    :param token: 认证 token（Zilliz Cloud 必填，本地可空）
    :param collection_name: 集合名（多租户可按 tenant 分集合）
    :param dim: 向量维度（必须与 embedder.dim() 一致）
    :param metric_type: 相似度类型，默认 "COSINE"（Milvus 2.3+）
    """

    def __init__(
        self,
        uri: str = "localhost:19530",
        token: str | None = None,
        collection_name: str = "stdrag_chunks",
        dim: int = 1024,
        metric_type: str = "COSINE",
    ) -> None:
        if not _PYMILVUS_AVAILABLE:
            raise ImportError(
                "MilvusVectorStore 需要 pymilvus：pip install pymilvus"
            )
        # pymilvus 3.0+ 要求 URI 带 scheme；接受 "host:port" 自动补 http://
        resolved_uri = uri
        if "://" not in uri and not uri.endswith(".db"):
            resolved_uri = f"http://{uri}"
        # 先检查 TCP 连接，避免 pymilvus 阻塞等待
        self._check_connection(resolved_uri)
        self._client = _MilvusClient(uri=resolved_uri, token=token)
        self.collection_name = collection_name
        self.dim = dim
        self.metric_type = metric_type
        self._ensure_collection()

    def _check_connection(self, uri: str) -> None:
        """检查 Milvus 连接是否可用，不可用则立即报错。"""
        import socket
        host_port = uri.replace("http://", "").replace("https://", "").split("/")[0]
        host = host_port.split(":")[0]
        port = int(host_port.split(":")[1]) if ":" in host_port else 19530

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        try:
            result = sock.connect_ex((host, port))
            sock.close()
            if result != 0:
                raise RuntimeError(
                    f"\n"
                    f"{'='*60}\n"
                    f"Milvus 向量库连接失败\n"
                    f"{'='*60}\n"
                    f"连接地址: {host}:{port}\n"
                    f"错误: 无法建立 TCP 连接 (端口 {port} 未监听)\n"
                    f"\n"
                    f"请确保 Milvus 服务已启动，或修改配置使用其他向量库。\n"
                    f"Docker 启动命令:\n"
                    f"  docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest standalone\n"
                    f"{'='*60}\n"
                )
        except socket.error as e:
            sock.close()
            raise RuntimeError(
                f"\n"
                f"{'='*60}\n"
                f"Milvus 向量库连接失败\n"
                f"{'='*60}\n"
                f"连接地址: {host}:{port}\n"
                f"错误: {e}\n"
                f"\n"
                f"请确保 Milvus 服务已启动，或修改配置使用其他向量库。\n"
                f"Docker 启动命令:\n"
                f"  docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest standalone\n"
                f"{'='*60}\n"
            )

    def _ensure_collection(self) -> None:
        """确保集合存在，不存在则创建。"""
        if self._client.has_collection(self.collection_name):
            return
        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("chunk_id", _DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("vector", _DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field("doc_id", _DataType.VARCHAR, max_length=128)
        schema.add_field("tenant_id", _DataType.VARCHAR, max_length=64)
        schema.add_field("kb_id", _DataType.VARCHAR, max_length=64)
        schema.add_field("content", _DataType.VARCHAR, max_length=65535)
        schema.add_field("section", _DataType.VARCHAR, max_length=256)
        schema.add_field("meta", _DataType.JSON)
        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector", index_type="AUTOINDEX", metric_type=self.metric_type,
        )
        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        assert len(chunks) == len(vectors)
        if not chunks:
            return
        rows: list[dict[str, Any]] = []
        for c, v in zip(chunks, vectors):
            content_bytes = (c.content or "").encode("utf-8")
            if len(content_bytes) > 65000:
                content = content_bytes[:65000].decode("utf-8", errors="ignore")
            else:
                content = c.content or ""
            rows.append({
                "chunk_id": c.chunk_id,
                "vector": v,
                "doc_id": c.doc_id,
                "tenant_id": c.tenant_id,
                "kb_id": str(c.meta.get("kb_id", "default")),
                "content": content,
                "section": _truncate_str(c.section or "", max_bytes=256),
                "meta": _jsonable(c.meta or {}),
            })
        self._client.upsert(collection_name=self.collection_name, data=rows)

    def search(self, query_vec: list[float], top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]:
        expr = _build_expr(filters)
        try:
            res = self._client.search(
                collection_name=self.collection_name,
                data=[query_vec],
                limit=top_k,
                filter=expr or "",
                output_fields=["chunk_id", "doc_id", "tenant_id",
                               "content", "section", "meta"],
            )
        except Exception:
            return []
        out: list[tuple[Chunk, float]] = []
        if not res:
            return out
        hits = res[0] if isinstance(res, list) else res
        for hit in hits:
            entity = hit.get("entity", {}) if isinstance(hit, dict) else {}
            distance = hit.get("distance", 0.0) if isinstance(hit, dict) else getattr(hit, "distance", 0.0)
            score = _distance_to_score(distance, self.metric_type)
            chunk = _entity_to_chunk(entity)
            out.append((chunk, score))
        return out

    def delete_by_doc(self, doc_id: str) -> int:
        """按 doc_id 删除所有 chunks。Milvus 不直接返回删除数，先查再删。"""
        # 查询该 doc_id 下的 chunk_ids
        res = self._client.query(
            collection_name=self.collection_name,
            filter=f'doc_id == "{doc_id}"',
            output_fields=["chunk_id"],
        )
        count = len(res) if res else 0
        if count:
            self._client.delete(
                collection_name=self.collection_name,
                filter=f'doc_id == "{doc_id}"',
            )
        return count

    def drop_collection(self, collection_name: str) -> None:
        """删除整个集合。"""
        try:
            self._client.drop_collection(collection_name)
        except Exception:
            # 集合可能不存在，忽略
            pass

    def get_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        # Milvus query 的 in 表达式
        ids_str = ", ".join(f'"{cid}"' for cid in chunk_ids)
        res = self._client.query(
            collection_name=self.collection_name,
            filter=f'chunk_id in [{ids_str}]',
            output_fields=["chunk_id", "doc_id", "tenant_id",
                           "content", "section", "meta"],
        )
        out: list[Chunk] = []
        for entity in (res or []):
            out.append(_entity_to_chunk(entity))
        return out


def _build_expr(filters: dict | None) -> str:
    """把 filters dict 转成 Milvus boolean 表达式。"""
    if not filters:
        return ""
    parts: list[str] = []
    for k, v in filters.items():
        if k == "tenant_id":
            parts.append(f'tenant_id == "{v}"')
        elif k == "doc_id":
            parts.append(f'doc_id == "{v}"')
        elif k == "kb_id":
            parts.append(f'kb_id == "{v}"')
        elif k == "access_groups":
            # JSON 数组包含任意一个用户组
            groups = list(v or [])
            if groups:
                ors = " or ".join(f'ARRAY_CONTAINS(access_groups, "{g}")' for g in groups)
                parts.append(f'({ors})')
    return " and ".join(parts)


def _distance_to_score(distance: float, metric_type: str) -> float:
    """Milvus distance → 0~1 相似度分数。"""
    if metric_type == "COSINE":
        return float(distance)  # COSINE distance 已是相似度
    if metric_type == "IP":
        return float(distance)
    # L2: 1 / (1 + d)
    return 1.0 / (1.0 + float(distance))


def _entity_to_chunk(entity: dict) -> Chunk:
    return Chunk(
        chunk_id=entity.get("chunk_id", ""),
        doc_id=entity.get("doc_id", ""),
        tenant_id=entity.get("tenant_id", "default"),
        content=entity.get("content", ""),
        section=entity.get("section") or None,
        meta=entity.get("meta") or {},
    )


def _jsonable(obj: Any) -> Any:
    """递归把 meta 中的非 JSON 类型转成 JSON 兼容。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    # 非原生 JSON 类型 → str
    return str(obj)


def _truncate_str(s: str, max_bytes: int = 256) -> str:
    """截断字符串，确保字节长度不超过 max_bytes。"""
    if not s:
        return ""
    encoded = s.encode("utf-8")
    if len(encoded) <= max_bytes:
        return s
    # 截断并解码，忽略不完整的字符
    return encoded[:max_bytes].decode("utf-8", errors="ignore")
