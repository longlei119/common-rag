# DuReader 数据导入指南

## 数据集位置

| 数据集 | 文档数量 | 查询数量 | 位置 |
|--------|---------|---------|------|
| DuReader Full | 100,001 | 2,000 | `~/.cache/standard-rag/benchmarks/dureader/corpus.jsonl` |
| DuReader 5K | 5,000 | 1,055 | 从 DuReader Full 筛选，文档 ID 在 `data/dureader_5k/qrels.tsv` |

## 导入脚本

### 1. 高效导入 DuReader 5K（推荐）

```bash
# 测试导入 10 个
python scripts/ingest_dureader_5k_fast.py --limit 10

# 导入全部 5000 个
python scripts/ingest_dureader_5k_fast.py --limit 5000 --batch 100

# 使用 GPU（如果可用）
python scripts/ingest_dureader_5k_fast.py --device cuda
```

**参数说明：**
- `--limit`: 导入文档数量（默认 5000）
- `--collection`: Milvus collection 名称（默认 `dureader_small`）
- `--batch`: 批量 embedding 大小（默认 100，建议 100-200）
- `--device`: 设备选择（`auto`/`cpu`/`cuda`，默认自动检测）

**特性：**
- 自动检测 GPU，无 GPU 时使用 CPU
- 进度保存在 `data/ingest_5k_progress.json`，支持中断恢复
- 大批量 embedding 提升效率

### 2. 导入 DuReader Full（10 万篇）

```bash
python scripts/ingest_dureader_fast.py --count 100000 --prefix dureader_full_
```

## 进度查看

```bash
# 查看进度文件
cat data/ingest_5k_progress.json

# 查看后台任务输出（Windows）
cat $TEMP/claude/D--project-ai-coder-standard-rag/*/tasks/*.output
```

## Milvus 连接信息

- 地址：`localhost:19530`
- 默认 collection：`dureader_small`

## Embedding 配置

- 模型：BGE-M3（本地）
- 维度：1024
- 本地模型路径：`C:/tmp/bge-m3-local`

## 预估时间

| 设备 | 速率 | 5000 篇耗时 |
|------|------|------------|
| CPU | ~0.5-1 篇/秒 | ~1.5-3 小时 |
| GPU | ~10-20 篇/秒 | ~5-10 分钟 |

## 后台运行

```bash
# 使用 nohup（Linux/Mac）
nohup python scripts/ingest_dureader_5k_fast.py &

# Windows 后台运行
start /B python scripts/ingest_dureader_5k_fast.py
```