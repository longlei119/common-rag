"""evaluate benchmarks 全集 + downloader 测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from standard_rag.evaluate.benchmarks import (
    BeirAdapter,
    BenchmarkDataset,
    CustomBenchmark,
    DuReaderBenchmark,
    MtebZhBenchmark,
)
from standard_rag.evaluate.benchmarks.base import BenchmarkSample
from standard_rag.evaluate.benchmarks.registry import build_benchmark
from standard_rag.evaluate.downloader import (
    download_benchmark,
    is_cached,
    cache_dir,
    benchmark_path,
)


def test_mini_is_benchmark():
    from standard_rag.evaluate.benchmarks import MiniBenchmark
    bm = MiniBenchmark()
    assert isinstance(bm, BenchmarkDataset)
    assert bm.name == "mini"


def test_custom_benchmark_from_dict():
    """CustomBenchmark 接收业务自定义 corpus/queries/qrels。"""
    bm = CustomBenchmark(
        corpus={"d1": "RAG 是检索增强生成", "d2": "向量检索是 RAG 的核心"},
        queries={"q1": "什么是 RAG"},
        qrels={"q1": ["d1"]},
        name="custom",
    )
    corpus, queries, qrels = bm.load()
    assert corpus["d1"].startswith("RAG")
    assert queries["q1"] == "什么是 RAG"
    assert qrels["q1"] == ["d1"]


def test_custom_to_samples():
    bm = CustomBenchmark(
        corpus={"d1": "a", "d2": "b"},
        queries={"q1": "x", "q2": "y"},
        qrels={"q1": ["d1"], "q2": ["d2"]},
    )
    samples = bm.to_samples()
    assert len(samples) == 2
    assert all(isinstance(s, BenchmarkSample) for s in samples)


def test_mteb_zh_is_benchmark():
    bm = MtebZhBenchmark()
    assert isinstance(bm, BenchmarkDataset)
    assert bm.name == "mteb_zh"


def test_dureader_is_benchmark():
    bm = DuReaderBenchmark()
    assert isinstance(bm, BenchmarkDataset)
    assert bm.name == "dureader"


def test_build_benchmark_registry():
    """build_benchmark 按名解析到对应类。"""
    from standard_rag.evaluate.benchmarks import MiniBenchmark
    assert isinstance(build_benchmark("mini"), MiniBenchmark)
    assert isinstance(build_benchmark("mteb_zh"), MtebZhBenchmark)
    assert isinstance(build_benchmark("dureader"), DuReaderBenchmark)
    assert build_benchmark("unknown") is None


def test_downloader_cache_dir_env(tmp_path, monkeypatch):
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    assert cache_dir() == tmp_path
    assert benchmark_path("mini") == tmp_path / "mini"


def test_downloader_is_cached_false_then_true(tmp_path, monkeypatch):
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    assert not is_cached("mini")
    download_benchmark("mini")
    assert is_cached("mini")


def test_downloader_unknown_benchmark(tmp_path, monkeypatch):
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    with pytest.raises(NotImplementedError):
        download_benchmark("nonexistent_benchmark")


def test_downloader_writes_manifest(tmp_path, monkeypatch):
    """下载后写 manifest.json 记录来源/时间/校验和。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    p = download_benchmark("mini")
    manifest = p / "manifest.json"
    assert manifest.exists()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["name"] == "mini"
    assert "downloaded_at" in data
    assert "files" in data


def test_beir_adapter_loads_local(tmp_path):
    """BeirAdapter 从本地目录加载 corpus.jsonl/queries.jsonl/qrels/test.tsv。"""
    d = tmp_path / "beir-test"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "title": "T", "text": "正文"}) + "\n",
        encoding="utf-8",
    )
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "查询"}) + "\n", encoding="utf-8",
    )
    (d / "qrels").mkdir()
    (d / "qrels" / "test.tsv").write_text(
        "qid\tdoc_id\tscore\nq1\td1\t1\n", encoding="utf-8",
    )
    bm = BeirAdapter(local_dir=str(d), name="beir-test")
    corpus, queries, qrels = bm.load()
    assert corpus["d1"] == "T\n正文"
    assert queries["q1"] == "查询"
    assert qrels["q1"] == ["d1"]


def test_mteb_zh_loads_when_cached(tmp_path, monkeypatch):
    """mteb_zh 在缓存目录就绪时返回数据；缓存结构同 BEIR。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    d = tmp_path / "mteb_zh"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "title": "", "text": "中文文档"}) + "\n",
        encoding="utf-8",
    )
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "中文查询"}) + "\n", encoding="utf-8",
    )
    (d / "qrels").mkdir()
    (d / "qrels" / "test.tsv").write_text(
        "qid\tdoc_id\tscore\nq1\td1\t1\n", encoding="utf-8",
    )
    bm = MtebZhBenchmark()
    corpus, queries, qrels = bm.load()
    assert corpus["d1"] == "中文文档"
    assert qrels["q1"] == ["d1"]


def test_dureader_loads_when_cached(tmp_path, monkeypatch):
    """DuReaderBenchmark 从缓存加载。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    d = tmp_path / "dureader"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "title": "", "text": "DuReader 文档"}) + "\n",
        encoding="utf-8",
    )
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "DuReader 查询"}) + "\n", encoding="utf-8",
    )
    (d / "qrels").mkdir()
    (d / "qrels" / "test.tsv").write_text(
        "qid\tdoc_id\tscore\nq1\td1\t1\n", encoding="utf-8",
    )
    bm = DuReaderBenchmark()
    corpus, queries, qrels = bm.load()
    assert corpus["d1"] == "DuReader 文档"


def test_download_idempotent(tmp_path, monkeypatch):
    """重复下载不报错；manifest 仍存在。"""
    monkeypatch.setenv("STDRAG_CACHE_DIR", str(tmp_path))
    p1 = download_benchmark("mini")
    p2 = download_benchmark("mini")
    assert p1 == p2
    assert (p1 / "manifest.json").exists()
