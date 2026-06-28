# 离线部署指南

本指南帮助你在离线环境中部署 standard-rag。

## 1. 默认配置（零依赖模式）

项目自带 `configs/default.yaml`，使用：
- `hashing` embedder（无需模型）
- `inmemory` vector_store（无需数据库）
- `stub` LLM（无需 API）

**直接运行**：
```bash
pip install -r requirements.txt
python -c "from standard_rag.sdk import RAGClient; rag = RAGClient(); print('OK')"
```

## 2. 离线部署 bge-small-zh 模型

### 2.1 在有网络的机器上下载模型

```bash
# 方法一：使用 huggingface-cli
pip install huggingface-hub
huggingface-cli download BAAI/bge-small-zh-v1.5 --local-dir models/bge-small-zh-v1.5

# 方法二：使用 Python
python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
model.save('models/bge-small-zh-v1.5')
"
```

### 2.2 拷贝到离线机器

将 `models/bge-small-zh-v1.5` 目录拷贝到离线机器的项目目录。

### 2.3 修改配置使用本地模型

在 `configs/default.yaml` 中：
```yaml
embedder:
  provider: bge_small_zh
  model: models/bge-small-zh-v1.5
  dim: 512
  device: cpu
```

## 3. SQLite 元数据存储

项目使用 SQLite 存储文档元数据：
- 首次运行自动创建 `meta.db`
- 无需预先安装数据
- 空数据库也能正常运行

## 4. 向量数据库选项

### 4.1 内存模式（默认，无需部署）

```yaml
vector_store:
  provider: inmemory
```

### 4.2 Milvus 模式（需要部署 Milvus）

```yaml
vector_store:
  provider: milvus
  uri: http://127.0.0.1:19530
```

离线部署 Milvus：
```bash
# 使用 Docker Compose
docker-compose up -d
```

## 5. 快速启动

```bash
# 安装依赖
pip install -r requirements.txt

# 启动服务器（使用默认配置）
python -c "
import os
os.environ['STDRAG_CONFIG_PATH'] = 'configs/default.yaml'
from standard_rag.server.app import create_app
import uvicorn
app = create_app()
uvicorn.run(app, host='0.0.0.0', port=8000)
"

# 或使用启动脚本
python run_server.py
```

## 6. 测试验证

```bash
curl http://localhost:8000/health
# 返回 {"status":"ok","version":"0.1.0"}
```