"""管理路由：配置查看/热更新 + OpenAPI + Milvus 集合管理。

设计文档 §4 第 145 行。所有路由接收 rag: RAGClient 实例。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from standard_rag.config import Settings
from standard_rag.sdk import RAGClient

# 默认配置文件路径
DEFAULT_CONFIG_PATH = "config.yaml"


def _get_config_path() -> str:
    """获取配置文件路径，优先使用环境变量。"""
    return os.environ.get("STDRAG_CONFIG_PATH", DEFAULT_CONFIG_PATH)


def register_admin(app: FastAPI, rag: RAGClient) -> None:
    """注册 /admin/* 路由。"""

    @app.get("/admin/config")
    async def get_config():
        return rag.settings.model_dump(mode="json")

    @app.get("/admin/config.yaml", response_class=PlainTextResponse)
    async def get_config_yaml():
        return rag.settings.to_yaml()

    @app.patch("/admin/config")
    async def patch_config(payload: dict[str, Any]):
        """局部更新配置（热生效，并持久化到 YAML 文件）。"""
        current = rag.settings.model_dump(mode="json")
        _deep_update(current, payload)
        rag.settings = Settings(**current)

        # 重新加载受影响的组件
        rag.reload_components()

        # 持久化到 YAML 文件
        config_path = _get_config_path()
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                f.write(rag.settings.to_yaml())
        except Exception:
            pass  # 忽略写入失败（可能是权限问题）

        return rag.settings.model_dump(mode="json")

    @app.post("/admin/config/save")
    async def save_config_to_file():
        """显式保存配置到 YAML 文件。"""
        config_path = _get_config_path()
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(rag.settings.to_yaml())
        return {"status": "ok", "path": config_path}

    @app.get("/admin/milvus/collections")
    async def get_milvus_collections():
        """获取 Milvus 所有集合及其统计信息。"""
        from pymilvus import MilvusClient

        settings = rag.settings
        if settings.vector_store.provider != "milvus":
            return {"error": "当前向量库不是 Milvus", "collections": []}

        uri = settings.vector_store.uri or "localhost:19530"
        if "://" not in uri and not uri.endswith(".db"):
            uri = f"http://{uri}"

        try:
            client = MilvusClient(uri=uri)
            collections = client.list_collections()
            result = []
            for coll_name in collections:
                try:
                    stats = client.get_collection_stats(collection_name=coll_name)
                    row_count = stats.get("row_count", 0)
                    result.append({
                        "name": coll_name,
                        "row_count": row_count,
                    })
                except Exception:
                    result.append({
                        "name": coll_name,
                        "row_count": 0,
                        "error": "获取统计失败",
                    })
            return {"collections": result}
        except Exception as e:
            return {"error": str(e), "collections": []}

    @app.post("/admin/llm/test")
    async def test_llm_connection(payload: dict[str, Any]):
        """测试 LLM 连接，返回延迟和响应预览。"""
        from openai import OpenAI
        import time

        base_url = payload.get("base_url")
        api_key = payload.get("api_key")
        model = payload.get("model")

        if not base_url or not model:
            raise HTTPException(status_code=400, detail="缺少 base_url 或 model 参数")

        try:
            # 创建 OpenAI 客户端
            client = OpenAI(
                base_url=base_url,
                api_key=api_key or "no-key",  # 有些本地服务不需要 key
            )

            # 发送测试请求
            start_time = time.time()
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "你好，这是一个连接测试。请简短回复。"}],
                max_tokens=50,
            )
            latency = int((time.time() - start_time) * 1000)

            # 提取响应预览
            response_preview = None
            if response.choices and len(response.choices) > 0:
                content = response.choices[0].message.content or ""
                response_preview = content[:100]  # 只显示前 100 字符

            return {
                "success": True,
                "model": model,
                "latency_ms": latency,
                "response_preview": response_preview,
            }

        except Exception as e:
            error_msg = str(e)
            # 简化错误信息
            if "Connection" in error_msg or "connect" in error_msg.lower():
                error_msg = "无法连接到服务器，请检查 Base URL 是否正确"
            elif "401" in error_msg or "Unauthorized" in error_msg:
                error_msg = "API Key 无效或未提供"
            elif "404" in error_msg or "Not Found" in error_msg:
                error_msg = "模型不存在或 Base URL 路径错误"
            elif "timeout" in error_msg.lower():
                error_msg = "连接超时，请检查网络或服务器状态"

            raise HTTPException(status_code=400, detail=error_msg)


def _deep_update(target: dict, patch: dict) -> None:
    """递归更新：patch 中的 dict 会深合并，标量直接覆盖。"""
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_update(target[k], v)
        else:
            target[k] = v
