"""启动脚本，设置环境变量后启动服务。"""
import os

os.environ['STDRAG_META_STORE_PATH'] = 'meta_api.db'
os.environ['STDRAG_CONFIG_PATH'] = 'config_api.yaml'

import uvicorn
from standard_rag.server.app import create_app

app = create_app()
uvicorn.run(app, host='0.0.0.0', port=8002)