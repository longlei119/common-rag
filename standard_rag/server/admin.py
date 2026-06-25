"""管理路由：配置查看/热更新 + OpenAPI。

设计文档 §4 第 145 行。所有路由接收 rag: RAGClient 实例。
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from standard_rag.config import Settings
from standard_rag.sdk import RAGClient


def register_admin(app: FastAPI, rag: RAGClient) -> None:
    """注册 /admin/* 路由。"""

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


def _deep_update(target: dict, patch: dict) -> None:
    """递归更新：patch 中的 dict 会深合并，标量直接覆盖。"""
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_update(target[k], v)
        else:
            target[k] = v
