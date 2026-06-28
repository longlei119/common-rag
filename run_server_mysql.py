"""启动脚本 - 使用 MySQL 配置。

用于文件入库功能测试。
"""

import uvicorn
from standard_rag.config import Settings
from standard_rag.server.app import create_app

# 从配置文件加载 Settings
settings = Settings.from_yaml_file('configs/mysql.yaml')
app = create_app(settings=settings)
uvicorn.run(app, host='0.0.0.0', port=8001)