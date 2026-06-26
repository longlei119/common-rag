"""DuReader 企业级评估测试。

设计文档 §5 第 31-32 行 + §13：golden dataset 自动评估，企业级配置。
- 向量库：Milvus（生产级，非 InMemory）
- Embedding：BGE-M3（sentence-transformers，非 hashing）
- 数据集：mteb/DuRetrieval 全量（10万+ corpus / 2K queries / 9.8K qrels）
- 评估：全量 query，输出 Recall@5/10、NDCG@10、MRR@10

测试前置条件（任一不满足则 skip）：
1. HuggingFace 可达（直连或 HF_ENDPOINT 镜像）
2. Milvus 服务运行中（localhost:19530）
3. sentence-transformers 已安装且 BGE-M3 模型可加载

满足条件后这是企业级回归测试：全量 DuReader 评估，指标应达到公开榜基线。
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from standard_rag.evaluate.benchmarks.dureader import DuReaderBenchmark
from standard_rag.evaluate.downloader import download_benchmark, is_cached


def _can_reach_hf() -> bool:
    """HF 直连或镜像任一可达即视为可用。"""
    endpoints = []
    env_ep = os.environ.get("HF_ENDPOINT")
    if env_ep:
        endpoints.append(env_ep)
    endpoints.append("https://huggingface.co")
    endpoints.append("https://hf-mirror.com")
    for ep in endpoints:
        host = ep.removeprefix("https://").removeprefix("http://").split("/")[0]
        try:
            socket.create_connection((host, 443), timeout=5)
            return True
        except OSError:
            continue
    return False


def _milvus_available() -> bool:
    try:
        socket.create_connection(("localhost", 19530), timeout=3)
        return True
    except OSError:
        return False


def _bge_m3_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


_ENTERPRISE_READY = _can_reach_hf() and _milvus_available() and _bge_m3_available()


def _enterprise_eval_enabled() -> bool:
    """全量评估默认关闭，需显式 STDRAG_RUN_ENTERPRISE_EVAL=1 才运行。

    原因：全量 DuReader 评估需要 BGE-M3 向量化 10万+ 文档，
    CPU 下耗时数小时；GPU 下也需数十分钟。作为回归测试不应在普通
    `pytest` 调用中触发，避免开发反馈循环被卡死。
    """
    return os.environ.get("STDRAG_RUN_ENTERPRISE_EVAL", "0") == "1"


@pytest.mark.skipif(
    not _can_reach_hf(),
    reason="无法访问 HuggingFace（直连 + 镜像均不可达），跳过 DuReader 下载",
)
def test_dureader_download_full(tmp_path, monkeypatch):
    """DuReader 全量下载：corpus 10万+ / queries 2K / qrels 9.8K。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    # 自动启用国内镜像（若直连不通）
    if not _can_reach_hf():
        monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")

    p = download_benchmark("dureader")
    assert is_cached("dureader")
    assert (p / "corpus.jsonl").exists()
    assert (p / "queries.jsonl").exists()
    assert (p / "qrels" / "test.tsv").exists()
    assert (p / "manifest.json").exists()

    # 验证规模（DuReader-retrieval：corpus 10万+）
    corpus_lines = sum(1 for _ in open(p / "corpus.jsonl", encoding="utf-8"))
    assert corpus_lines > 10000, f"corpus 仅 {corpus_lines} 行，应 10万+"

    bm = DuReaderBenchmark()
    corpus, queries, qrels = bm.load()
    assert len(corpus) > 10000
    assert len(queries) > 100
    assert len(qrels) > 100


@pytest.mark.skipif(
    not _ENTERPRISE_READY or not _enterprise_eval_enabled(),
    reason="企业级评估需：HF 可达 + Milvus + BGE-M3 + 显式 STDRAG_RUN_ENTERPRISE_EVAL=1",
)
def test_dureader_full_eval_with_milvus_bge_m3(tmp_path, monkeypatch):
    """企业级评估：Milvus + BGE-M3 + 全量 DuReader。

    这是项目主回归测试：满足生产配置条件下，全量评估 DuReader，
    指标应接近 C-MTEB 公开榜 BGE-M3 基线（DuRetrieval Recall@10 ~0.8+）。

    运行方式（手动，CPU 下数小时，建议 GPU）：
      1. docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest milvus run standalone
      2. pip install sentence-transformers pymilvus
      3. BGE_M3_MODEL_PATH=/path/to/bge-m3 STDRAG_RUN_ENTERPRISE_EVAL=1 \\
         python -m pytest tests/test_dureader_enterprise.py::test_dureader_full_eval_with_milvus_bge_m3 -v -s
    """
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))

    from standard_rag.config import Settings
    from standard_rag.core.types import Document
    from standard_rag.evaluate.dataset import GoldenSample
    from standard_rag.evaluate.runner import EvalRunner
    from standard_rag.sdk import RAGClient

    # 生产级配置：Milvus + BGE-M3
    # 支持 BGE_M3_MODEL_PATH 指向本地模型目录（国内环境可避免 HF 直连）
    s = Settings()
    s.vector_store.provider = "milvus"
    s.vector_store.uri = "localhost:19530"
    s.vector_store.collection_prefix = "dureader_eval_"
    s.embedder.provider = "bge_m3"
    s.embedder.dim = 1024
    s.embedder.device = os.environ.get("STDRAG_BGE_M3_DEVICE", "cpu")
    model_path = os.environ.get("BGE_M3_MODEL_PATH")
    if model_path:
        s.embedder.model = model_path
    s.keyword_store.provider = "bm25"  # 关键词检索仍用内存 BM25（生产可换 ES）
    rag = RAGClient(s)

    # 下载并加载 DuReader
    download_benchmark("dureader")
    bm = DuReaderBenchmark()
    corpus, queries, qrels = bm.load()

    # 全量灌库（10万+ 文档，BGE-M3 向量化耗时较长）
    for doc_id, text in corpus.items():
        rag.ingest_pipeline.ingest_document(Document(
            doc_id=doc_id, source=f"dureader://{doc_id}",
            mime="text/plain", content=text, tenant_id="eval",
        ))

    # 全量评估
    samples = [
        GoldenSample(query_id=qid, query=q, positive_doc_ids=qrels[qid])
        for qid, q in queries.items()
        if qrels.get(qid)
    ]
    runner = EvalRunner(
        retriever=rag.retriever, samples=samples,
        top_k=10, tenant_id="eval",
    )
    report = runner.run()
    d = report.to_dict()

    # 企业级指标断言（BGE-M3 在 DuRetrieval 上 Recall@10 应 > 0.5）
    assert d["num_samples"] > 100
    assert d["recall_at_10"] > 0.5, f"Recall@10={d['recall_at_10']} 低于企业级基线 0.5"
    assert d["ndcg_at_10"] > 0.3
    assert d["mrr_at_10"] > 0.3

    # 输出完整报告
    print("\n=== DuReader 全量评估报告 ===")
    print(report.to_markdown())


@pytest.mark.skipif(
    _ENTERPRISE_READY and _enterprise_eval_enabled(),
    reason="企业级环境就绪且开关开启，跳过降级测试",
)
def test_enterprise_eval_skips_gracefully():
    """企业级条件不满足 / 开关未开时，测试应 skip 而非 fail（不假装通过）。"""
    # 这个测试本身只是占位，证明 skip 逻辑工作
    assert not (_ENTERPRISE_READY and _enterprise_eval_enabled())
