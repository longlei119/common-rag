# 测试数据集说明

## 当前项目使用的测试数据集

### DuReader（纯文本检索基准）

**来源**: HuggingFace `mteb/DuRetrieval`

**数据位置**:
- 原始下载缓存: `C:\tmp\dureader_probe\` (parquet 格式)
- 转换后数据: `~/.cache/standard-rag/benchmarks/dureader/` (JSONL 格式)
- 合并后单文件: `data/dureader_corpus.json`

**数据结构**:
| 文件 | 数量 | 格式 |
|------|------|------|
| corpus.jsonl | 100,001 篇文档 | 纯文本问答片段 |
| queries.jsonl | 2,000 条查询 | 纯文本问题 |
| qrels/test.tsv | ~9,800 条关联 | query_id → doc_id 标注 |

**特点**:
- **纯文本数据**，无 PDF/Word/表格等复杂格式
- 文档来源于百度问答、百科等
- 用于评测检索系统的 Recall/MRR/NDCG

---

### BGE-M3 模型（Embedding 模型）

**数据位置**: `C:\tmp\bge-m3-local\`

| 文件 | 大小 | 说明 |
|------|------|------|
| pytorch_model.bin | 2.2 GB | 模型权重 |
| tokenizer.json | 17 MB | 分词器 |
| sentencepiece.bpe.model | 5 MB | BPE 分词模型 |
| config.json | 687 B | 模型配置 |

---

## 常见多格式测试数据集

当前 DuReader 是**纯文本检索基准**。如果需要包含 PDF、Word、表格等多格式的测试集，有以下选择：

### 1. BEIR Benchmark（推荐）

**来源**: https://github.com/beir-project/beir

包含多个子数据集，但仍是纯文本格式。

---

### 2. MTEB（Massive Text Embedding Benchmark）

**来源**: https://github.com/embeddings-benchmark/mteb

58 个数据集，覆盖检索、分类、聚类等任务，但仍是纯文本。

---

### 3. 企业级 RAG 测试集（需自行构建）

**现状**: 目前**没有公开的标准多格式测试集**（含 PDF/Word/表格 + Golden Dataset）

**原因**:
- PDF/Word 解析结果依赖具体工具（pdfplumber、pymupdf、docx 解析器各有差异）
- 表格结构提取结果不一致
- 无法定义统一的 "正确解析结果"

**建议方案**: 自行构建测试集

```
data/
├── enterprise_test/
│   ├── documents/
│   │   ├── pdf/
│   │   │   ├── doc1.pdf
│   │   │   └── doc2.pdf
│   │   ├── word/
│   │   │   ├── doc1.docx
│   │   │   └── doc2.docx
│   │   ├── tables/
│   │   │   ├── data1.xlsx
│   │   │   ├── data2.csv
│   │   └── mixed/
│   │       └── report.pdf  # 含图表的 PDF
│   ├── golden_dataset.json  # 标准答案
│   └── manifest.json        # 元信息
```

**Golden Dataset 格式示例**:

```json
[
  {
    "query_id": "q001",
    "query": "2023年销售额是多少",
    "positive_doc_ids": ["table/data1.xlsx"],
    "positive_chunks": [
      {
        "doc_id": "table/data1.xlsx",
        "chunk_id": "sheet1_row5",
        "content": "2023年销售额: 1.2亿元",
        "source_location": "Sheet1, Row 5, Column B"
      }
    ],
    "answer_ref": "1.2亿元",
    "doc_type": "xlsx"
  },
  {
    "query_id": "q002",
    "query": "合同签署日期",
    "positive_doc_ids": ["pdf/doc1.pdf"],
    "positive_chunks": [
      {
        "doc_id": "pdf/doc1.pdf",
        "chunk_id": "page3_para2",
        "content": "本合同于2023年5月15日签署",
        "source_location": "Page 3, Paragraph 2"
      }
    ],
    "answer_ref": "2023年5月15日",
    "doc_type": "pdf"
  }
]
```

---

### 4. 可参考的开源项目

| 项目 | 说明 |
|------|------|
| LlamaIndex Evaluation | 提供 RAG 评估框架，需自行准备数据 |
| RAGAS | 评估生成质量，不评估检索 |
| DeepEval | RAG 评估框架，需自定义数据 |

---

## 结论

**目前无公开的多格式 Golden Dataset**（含 PDF/Word/表格 + 标准答案）。

如果项目需要：
1. 自行构建测试集（采集真实文档 + 人工标注）
2. 或使用纯文本基准（如 DuReader）测试核心检索能力
3. 多格式解析能力需单独测试（用解析器单元测试）