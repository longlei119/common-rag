"""管理路由：配置查看/热更新 + OpenAPI。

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
    def get_config():
        return rag.settings.model_dump(mode="json")

    @app.get("/admin/config.yaml", response_class=PlainTextResponse)
    def get_config_yaml():
        return rag.settings.to_yaml()

    @app.patch("/admin/config")
    def patch_config(payload: dict[str, Any]):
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
    def save_config_to_file():
        """显式保存配置到 YAML 文件。"""
        config_path = _get_config_path()
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(rag.settings.to_yaml())
        return {"status": "ok", "path": config_path}


def _deep_update(target: dict, patch: dict) -> None:
    """递归更新：patch 中的 dict 会深合并，标量直接覆盖。

    特殊处理：api_key 值为 ********** 时忽略（这是 SecretStr 的脱敏显示）。
    """
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_update(target[k], v)
        elif k == "api_key" and v == "**********":
            pass  # 忽略脱敏后的占位符
        else:
            target[k] = v
