# standard-rag

可复用、可嵌入的 Python RAG 内核。

- 双模式：Advanced RAG（默认）+ Agentic RAG（Adaptive 路由按需升级）
- 自动文档识别 → 路由到最优解析与切分策略
- 默认本地 Embedding（BGE-M3），可网页切换外网 provider
- 内置 benchmark 自动下载 + golden dataset 自动评估

## 状态

v0.1 开发中。详见 `docs/00-需求与架构设计.md`。

## 快速开始

```bash
pip install -e ".[dev]"
pytest
```
