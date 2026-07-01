"""FastAPI 服务化封装。

设计文档 §4 第 142-146 行：server/ 拆为 app + routes + admin + static。
- app.py: create_app 工厂 + 挂载静态资源 + /
- routes.py: 业务路由（/ingest /retrieve /answer /docs /metrics /query_logs）
- eval_routes.py: 评估路由（/admin/benchmarks /admin/eval）
- admin.py: 配置管理路由（/admin/config /admin/config.yaml）
- static/index.html: 网页管理 UI（六页布局）
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from standard_rag.config import Settings
from standard_rag.sdk import RAGClient
from standard_rag.server.admin import register_admin
from standard_rag.server.routes import register_routes
from standard_rag.server.eval_routes import register_eval_routes
from standard_rag.server.file_import import register_file_import_routes

_STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, client: RAGClient | None = None) -> FastAPI:
    """构造 FastAPI 应用。可传入自定义 client（测试用）。"""
    app = FastAPI(
        title="standard-rag", version="0.1.0",
        docs_url=None, redoc_url=None, openapi_url="/admin/openapi.json",
    )
    rag = client or RAGClient(settings=settings)
    app.state.rag = rag

    register_routes(app, rag)
    register_eval_routes(app, rag)
    register_admin(app, rag)
    register_file_import_routes(app, rag)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (_STATIC_DIR / "index.html").read_text(encoding="utf-8")

    return app
