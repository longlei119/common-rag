"""启动脚本 - 使用默认配置（零依赖模式）。

可用于离线环境，无需模型、数据库、API。
"""
import os

# 使用默认配置
os.environ['STDRAG_CONFIG_PATH'] = 'configs/default.yaml'

import uvicorn
from standard_rag.server.app import create_app

app = create_app()
uvicorn.run(app, host='0.0.0.0', port=8000)