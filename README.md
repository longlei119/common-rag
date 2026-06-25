# standard-rag

可复用、可嵌入的 Python RAG 内核。

## 特性

- **双模式 RAG**：Advanced RAG（默认，线性检索+生成）+ Agentic RAG（ReAct 循环 + 自我纠错），Adaptive Router 按查询复杂度自动路由
- **自动文档识别**：按 MIME 类型路由到最优 loader + chunker（Markdown/HTML 结构感知、PDF 段落递归、代码 AST、Excel 行块等）
- **混合检索**：BM25 + Dense 并行召回 → RRF 融合 → MMR 去冗余
- **本地优先**：默认 hashing embedder（零依赖开箱即用），可网页切换 BGE-M3 / OpenAI / Cohere / Jina
- **配置热更新**：pydantic-settings 驱动，YAML / ENV（`STDRAG_` 前缀）/ 网页 PATCH 三路配置
- **评估流水线**：内置 mini benchmark，输出 Recall@K / NDCG@K / MRR / 延迟分位
- **可嵌入**：作为 Python 库 `RAGClient` 一行调用；也可作为 FastAPI 服务

## 安装

```bash
# 基础（仅核心，零外部依赖）
pip install -e .

# 按需选装可选依赖
pip install -e ".[dev]"          # pytest / httpx
pip install -e ".[loaders]"      # PDF / Word / Excel / PPT
pip install -e ".[embed]"        # sentence-transformers (BGE-M3)
pip install -e ".[vector]"       # chromadb
pip install -e ".[llm]"          # openai SDK
pip install -e ".[server]"       # fastapi / uvicorn
pip install -e ".[full]"         # 全部
```

## 快速开始

### 作为 Python 库

```python
from standard_rag import RAGClient

rag = RAGClient()                      # 默认 hashing + stub LLM，开箱即用
rag.ingest("README.md", tenant_id="t1")
results = rag.retrieve("什么是 RAG?", tenant_id="t1")
answer, result = rag.answer("什么是 RAG?", tenant_id="t1", mode="auto", return_trace=True)
print(answer, result.mode, result.confidence)
```

### 作为 HTTP 服务

```bash
pip install -e ".[server]"
python -m uvicorn standard_rag.server.app:create_app --factory --port 8002
```

打开 http://127.0.0.1:8002/ 进入网页管理台（六页：总览/配置/入库/检索/评估/监控），支持：

- 拖拽上传文件入库
- 在线编辑配置（embedder / vector_store / reranker / llm / 检索参数）
- 检索调试（执行轨迹 + 召回结果 + 最终回答）
- 一键跑 mini benchmark 评估

### 跑评估

```bash
python -m standard_rag eval --benchmark mini
```

## 配置

三路配置，优先级：显式构造 > ENV > YAML > 默认值。

```yaml
# config.yaml
embedder:
  provider: bge_m3          # hashing | bge_m3 | openai | cohere | jina
  model: BAAI/bge-m3
  device: cuda
vector_store:
  provider: inmemory        # inmemory | chroma | milvus
llm:
  provider: stub            # stub | openai_compat | vllm | ollama
retrieval:
  top_k: 10
  rrf_k: 60
  mmr_lambda: 0.5
ingest:
  chunk_size: 512
  chunk_overlap: 64
agent:
  max_steps: 5
  conf_thresh: 0.8
```

```bash
# ENV 覆盖（双下划线分隔嵌套）
STDRAG_EMBEDDER__PROVIDER=openai STDRAG_LLM__PROVIDER=vllm python -m uvicorn ...
```

```python
# 显式构造
rag = RAGClient.from_config_file("config.yaml")
```

## HTTP API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/upload` | multipart 文件上传，返回 source 路径 |
| POST | `/ingest` | 灌库（source 路径） |
| POST | `/retrieve` | 混合检索 |
| POST | `/answer` | 问答（auto/advanced/agentic） |
| GET | `/docs` | 文档列表 |
| GET | `/docs/{doc_id}` | 文档分块详情 |
| DELETE | `/docs/{doc_id}` | 删除文档 |
| GET | `/admin/config` | 当前配置（JSON） |
| GET | `/admin/config.yaml` | 当前配置（YAML） |
| PATCH | `/admin/config` | 局部热更新配置 |
| POST | `/admin/eval` | 跑 mini benchmark |
| GET | `/` | 网页管理台 |

## 模块结构

```
standard_rag/
  core/           # 数据类型 + 抽象接口
  loaders/        # Markdown/HTML/PDF/Word/Excel/PPT/Code + Router
  chunkers/       # 递归/结构感知/代码 AST + Router
  embedders/      # hashing（默认）/ bge_m3 / openai / cohere / jina
  stores/
    vector/       # inmemory（默认）/ chroma / milvus
    keyword/      # bm25（默认）/ elasticsearch
  retrieval/      # HybridRetriever（BM25+Dense+RRF+MMR）
  ingest/         # IngestPipeline（load→chunk→embed→upsert）
  llm/            # stub（默认）/ openai_compat / vllm / ollama
  generation/     # Answerer（context 拼接 + LLM 生成）
  agents/         # Grader + AdaptiveRouter + ReAct + AgenticRAG
  evaluate/       # metrics + EvalRunner + benchmarks
  server/         # FastAPI 服务 + 网页管理台
  config.py       # pydantic-settings 配置层
  sdk.py          # RAGClient 高层 SDK
  cli.py          # 命令行入口
```

## 开发

```bash
pip install -e ".[dev]"
pytest                    # 97 个测试
pytest tests/test_server.py -v
```

## 状态

v0.1。设计文档见 `docs/00-需求与架构设计.md`。

后续路线：
- 真实外网 embedder（openai/cohere/jina）实现
- reranker（bge-reranker-v2-m3）实现
- chroma / milvus 向量库适配
- BEIR / T2Retrieval benchmark 下载器
- 监控指标采集（Prometheus）
