"""启动服务器 - 使用 config_512.yaml"""
import os
os.environ['STDRAG_META_STORE_PATH'] = 'meta_512.db'
os.environ['STDRAG_CONFIG_PATH'] = 'config_512.yaml'

import uvicorn
from standard_rag.server.app import create_app

app = create_app()
uvicorn.run(app, host='0.0.0.0', port=8002)
