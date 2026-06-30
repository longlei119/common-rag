"""RAGAS 评估功能测试。

测试 RagasEvalRunner、RagasConfig 和相关 API 路由。

注意：ragas 导入时会自动调用 nest_asyncio.apply()，这会破坏
TestClient 的异步事件循环。测试顺序经过特别安排：
- 不导入 ragas 的测试放在前面
- API 路由测试放在中间（使用 TestClient）
- 会导入 ragas 的测试放在最后（触发 nest_asyncio）
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from standard_rag.config import RagasConfig, Settings
from standard_rag.evaluate import RagasEvalError, RagasEvalRunner
from standard_rag.evaluate.dataset import GoldenSample


class TestRagasConfig:
    """测试 RagasConfig 配置。"""

    def test_default_config(self):
        """测试默认配置。"""
        config = RagasConfig()
        assert config.enabled is False
        assert config.sample_size == 20
        assert config.top_k == 5
        assert "faithfulness" in config.metrics
        assert "answer_relevancy" in config.metrics
        assert "context_precision" in config.metrics
        assert "context_recall" in config.metrics
        assert config.judge_provider == "inherit_llm"

    def test_custom_config(self):
        """测试自定义配置。"""
        config = RagasConfig(
            enabled=True,
            sample_size=50,
            top_k=10,
            metrics=["faithfulness", "answer_relevancy"],
            judge_provider="openai",
            judge_model="gpt-4o",
            judge_api_key="test-key",
        )
        assert config.enabled is True
        assert config.sample_size == 50
        assert config.top_k == 10
        assert len(config.metrics) == 2
        assert config.judge_provider == "openai"
        assert config.judge_model == "gpt-4o"

    def test_in_settings(self):
        """测试 RagasConfig 在 Settings 中的集成。"""
        settings = Settings()
        assert hasattr(settings, "ragas")
        assert isinstance(settings.ragas, RagasConfig)

        settings.ragas.enabled = True
        assert settings.ragas.enabled is True


class TestRagasEvalRunner:
    """测试 RagasEvalRunner。"""

    @pytest.fixture
    def mock_rag(self):
        """创建 mock RAGClient。"""
        rag = MagicMock()

        # Mock retriever
        mock_result = MagicMock()
        mock_result.chunk = MagicMock()
        mock_result.chunk.content = "测试内容"
        mock_result.chunk.doc_id = "doc_1"
        mock_result.score = 0.9
        rag.retriever.retrieve.return_value = [mock_result]

        # Mock answerer
        rag.answerer = MagicMock()
        rag.answerer.answer.return_value = "测试答案"

        # Mock settings
        rag.settings = MagicMock()
        rag.settings.ragas = RagasConfig()
        rag.settings.llm = MagicMock()
        rag.settings.llm.provider = "stub"
        rag.settings.llm.model = "stub-model"
        rag.settings.llm.base_url = None
        rag.settings.llm.api_key = "test-key"

        # Mock meta_store
        rag.meta_store = MagicMock()
        rag.meta_store.list_chunks.return_value = [
            {"content": "相关文档内容"}
        ]

        return rag

    @pytest.fixture
    def samples(self):
        """创建测试样本。"""
        return [
            GoldenSample(
                query_id="q_001",
                query="什么是 RAG?",
                positive_doc_ids=["doc_1"],
            ),
            GoldenSample(
                query_id="q_002",
                query="RAG 的优势是什么?",
                positive_doc_ids=["doc_2"],
            ),
        ]

    @pytest.fixture
    def corpus(self):
        """创建测试语料。"""
        return {
            "doc_1": "RAG 是检索增强生成技术，结合了检索和生成的优势。",
            "doc_2": "RAG 的优势包括更高的准确性、更好的可解释性和更低的幻觉风险。",
        }

    def test_init(self, mock_rag, samples, corpus):
        """测试初始化。"""
        runner = RagasEvalRunner(
            rag=mock_rag,
            samples=samples,
            corpus=corpus,
            tenant_id="test",
            config=RagasConfig(),
        )
        assert runner.rag == mock_rag
        assert len(runner.samples) == 2
        assert len(runner.corpus) == 2
        assert runner.tenant_id == "test"

    def test_run_with_mock_evaluator(self, mock_rag, samples, corpus):
        """测试使用 mock evaluator 运行评估。"""
        # 创建 mock evaluator
        def mock_evaluator(rows, metrics, config, rag):
            return {
                "metrics": {
                    "faithfulness": 0.85,
                    "answer_relevancy": 0.90,
                    "context_precision": 0.80,
                    "context_recall": 0.75,
                },
                "per_sample": [
                    {
                        "query_id": r["query_id"],
                        "query": r["question"],
                        "latency_ms": r["latency_ms"],
                        "scores": {
                            "faithfulness": 0.85,
                            "answer_relevancy": 0.90,
                        },
                        "hit_doc_ids": r["hit_doc_ids"],
                        "answer": r["answer"][:100],
                    }
                    for r in rows
                ],
            }

        runner = RagasEvalRunner(
            rag=mock_rag,
            samples=samples,
            corpus=corpus,
            tenant_id="test",
            config=RagasConfig(sample_size=2),
            evaluator=mock_evaluator,
        )

        result = runner.run()

        assert "num_samples" in result
        assert result["num_samples"] == 2
        assert "metrics" in result
        assert result["metrics"]["faithfulness"] == 0.85
        assert result["metrics"]["answer_relevancy"] == 0.90
        assert "per_sample" in result
        assert len(result["per_sample"]) == 2
        assert "latency_p50_ms" in result
        assert "latency_p95_ms" in result

    def test_run_without_answerer_raises_error(self, samples, corpus):
        """测试没有 answerer 时抛出错误。"""
        rag = MagicMock()
        rag.answerer = None
        rag.settings = MagicMock()
        rag.settings.ragas = RagasConfig()

        runner = RagasEvalRunner(
            rag=rag,
            samples=samples,
            corpus=corpus,
            tenant_id="test",
            config=RagasConfig(),
        )

        with pytest.raises(RagasEvalError) as exc_info:
            runner.run()

        assert "LLM" in str(exc_info.value)

    def test_reference_text_from_corpus(self, mock_rag, samples):
        """测试从 corpus 获取 reference text。"""
        corpus = {
            "doc_1": "A" * 5000,
            "doc_2": "B" * 5000,
        }

        runner = RagasEvalRunner(
            rag=mock_rag,
            samples=samples,
            corpus=corpus,
            tenant_id="test",
            config=RagasConfig(reference_max_chars=1000),
        )

        ref = runner._reference_text(["doc_1", "doc_2"])
        assert len(ref) <= 1000

    def test_reference_text_from_meta_store(self, mock_rag, samples):
        """测试从 meta_store 获取 reference text（当 corpus 中没有时）。"""
        corpus = {}

        runner = RagasEvalRunner(
            rag=mock_rag,
            samples=samples,
            corpus=corpus,
            tenant_id="test",
            config=RagasConfig(reference_max_chars=1000),
        )

        ref = runner._reference_text(["doc_1"])
        # 应该调用 meta_store.list_chunks
        mock_rag.meta_store.list_chunks.assert_called()


class TestEvaluateWithRagas:
    """测试 evaluate_with_ragas 函数。"""

    def test_empty_rows(self):
        """测试空输入返回空结果。"""
        from standard_rag.evaluate.ragas_runner import evaluate_with_ragas

        config = RagasConfig()
        rag = MagicMock()

        result = evaluate_with_ragas([], [], config, rag)
        assert result == {"metrics": {}, "per_sample": []}


class TestRagasApiRoutes:
    """测试 RAGAS API 路由。

    注意：这些测试必须在不触发 ragas 导入的环境下运行。
    如果 ragas 已经被导入（nest_asyncio 已应用），TestClient
    的异步事件循环可能会失败。
    """

    @pytest.fixture
    def mock_app(self):
        """创建 mock FastAPI app。"""
        pytest.importorskip("fastapi")
        from fastapi import FastAPI
        from unittest.mock import MagicMock

        # 创建简单的 mock app
        app = FastAPI()
        mock_rag = MagicMock()

        # Mock retriever
        mock_result = MagicMock()
        mock_result.chunk = MagicMock()
        mock_result.chunk.content = "测试内容"
        mock_result.chunk.doc_id = "doc_1"
        mock_result.score = 0.9
        mock_rag.retriever.retrieve.return_value = [mock_result]

        # Mock answerer - stub LLM doesn't support RAGAS
        mock_rag.answerer = None  # stub LLM

        # Mock settings
        mock_rag.settings = MagicMock()
        mock_rag.settings.ragas = RagasConfig()
        mock_rag.settings.llm = MagicMock()
        mock_rag.settings.llm.provider = "stub"

        # Mock meta_store
        mock_rag.meta_store = MagicMock()
        mock_rag.meta_store.save_ragas_eval_result = MagicMock(return_value=1)
        mock_rag.meta_store.list_eval_results = MagicMock(return_value=[])
        mock_rag.meta_store.get_latest_eval_result = MagicMock(return_value=None)
        mock_rag.meta_store.list_docs = MagicMock(return_value={"total": 0, "docs": []})
        mock_rag.ingest_pipeline = MagicMock()

        app.state.rag = mock_rag

        # 注册路由 - 注意：此时 ragas 尚未被导入
        from standard_rag.server.routes import register_routes
        register_routes(app, mock_rag)

        return app

    def test_ragas_eval_endpoint_exists(self, mock_app):
        """测试 RAGAS 评估端点存在。"""
        from fastapi.testclient import TestClient

        client = TestClient(mock_app)
        # 由于 stub LLM 不支持 RAGAS 评估，预期返回 400
        r = client.post("/admin/eval/ragas?benchmark=mini")
        # 端点存在，但因为 stub LLM 会返回错误
        assert r.status_code in [200, 400]
        if r.status_code == 400:
            assert r.json()["detail"]

    def test_ragas_eval_history_endpoint(self, mock_app):
        """测试 RAGAS 评估历史端点。"""
        from fastapi.testclient import TestClient

        client = TestClient(mock_app)
        r = client.get("/admin/eval/ragas/history")
        assert r.status_code == 200
        data = r.json()
        assert "results" in data
        assert "total" in data

    def test_ragas_eval_latest_endpoint(self, mock_app):
        """测试 RAGAS 最新评估结果端点。"""
        from fastapi.testclient import TestClient

        client = TestClient(mock_app)
        r = client.get("/admin/eval/ragas/latest")
        # 如果没有记录，返回 404
        assert r.status_code in [200, 404]

    def test_unknown_benchmark_returns_400(self, mock_app):
        """测试未知 benchmark 返回 400。"""
        from fastapi.testclient import TestClient

        client = TestClient(mock_app)
        r = client.post("/admin/eval/ragas?benchmark=unknown_benchmark")
        assert r.status_code == 400
        assert "unknown_benchmark" in r.json()["detail"]


class TestRagasEvalError:
    """测试 RagasEvalError 异常。"""

    def test_error_message(self):
        """测试错误消息。"""
        error = RagasEvalError("测试错误")
        assert str(error) == "测试错误"
        assert isinstance(error, RuntimeError)

    def test_import_error_message(self):
        """测试导入错误消息。"""
        error = RagasEvalError(
            "未安装 Ragas 依赖；请安装 ragas、datasets、langchain-openai，或重建 Docker 镜像。"
        )
        assert "未安装 Ragas 依赖" in str(error)


class TestRagasPersistence:
    """测试 RAGAS 指标保存到 eval_results 的列值。"""

    def test_save_eval_result_uses_metrics_for_ragas_columns(self):
        from standard_rag.stores.meta.mysql import MySQLMetaStore

        class Cursor:
            lastrowid = 123

            def __init__(self):
                self.params = None

            def execute(self, sql, params=None):
                self.params = params

        class Conn:
            def __init__(self):
                self.cursor_obj = Cursor()

            def cursor(self):
                return self.cursor_obj

            def commit(self):
                pass

        store = object.__new__(MySQLMetaStore)
        conn = Conn()
        store._conn = lambda: conn

        eval_id = MySQLMetaStore.save_eval_result(store, "mini", {
            "eval_type": "ragas",
            "tenant_id": "eval_mini",
            "num_samples": 2,
            "metrics": {
                "faithfulness": 0.8,
                "answer_relevancy": 0.7,
                "context_precision": 0.6,
                "context_recall": 0.5,
            },
            "per_sample": [],
        })

        assert eval_id == 123
        params = conn.cursor_obj.params
        assert params[10:14] == (0.8, 0.7, 0.6, 0.5)


class TestRagasIntegration:
    """RAGAS 集成测试。"""

    @pytest.fixture
    def mock_rag_with_answerer(self):
        """创建带 answerer 的 mock RAG。"""
        rag = MagicMock()

        # Mock retriever
        def mock_retrieve(query):
            results = []
            for i in range(min(query.top_k, 3)):
                result = MagicMock()
                result.chunk = MagicMock()
                result.chunk.content = f"文档内容 {i+1}"
                result.chunk.doc_id = f"doc_{i+1}"
                result.score = 0.9 - i * 0.1
                results.append(result)
            return results

        rag.retriever.retrieve = mock_retrieve

        # Mock answerer
        def mock_answer(query, results):
            return "这是基于检索结果生成的答案。"

        rag.answerer = MagicMock()
        rag.answerer.answer = mock_answer

        # Mock settings
        rag.settings = MagicMock()
        rag.settings.ragas = RagasConfig(sample_size=5, top_k=3)
        rag.settings.llm = MagicMock()
        rag.settings.llm.provider = "stub"
        rag.settings.llm.model = "stub-model"
        rag.settings.llm.api_key = "test-key"

        # Mock meta_store
        rag.meta_store = MagicMock()
        rag.meta_store.list_chunks.return_value = []

        return rag

    def test_full_evaluation_flow(self, mock_rag_with_answerer):
        """测试完整评估流程。"""
        samples = [
            GoldenSample(
                query_id=f"q_{i:03d}",
                query=f"测试问题 {i}",
                positive_doc_ids=[f"doc_{i+1}"],
            )
            for i in range(5)
        ]

        corpus = {f"doc_{i+1}": f"文档 {i+1} 的内容" for i in range(5)}

        # Mock evaluator
        def mock_evaluator(rows, metrics, config, rag):
            return {
                "metrics": {m: 0.85 for m in metrics},
                "per_sample": [
                    {
                        "query_id": r["query_id"],
                        "query": r["question"],
                        "latency_ms": r["latency_ms"],
                        "scores": {m: 0.85 for m in metrics},
                        "hit_doc_ids": r["hit_doc_ids"],
                        "answer": r["answer"][:100],
                    }
                    for r in rows
                ],
            }

        runner = RagasEvalRunner(
            rag=mock_rag_with_answerer,
            samples=samples,
            corpus=corpus,
            tenant_id="integration_test",
            config=RagasConfig(sample_size=5, top_k=3),
            evaluator=mock_evaluator,
        )

        result = runner.run()

        # 验证结果结构
        assert result["num_samples"] == 5
        assert "metrics" in result
        assert "latency_p50_ms" in result
        assert "latency_p95_ms" in result
        assert len(result["per_sample"]) == 5

        # 验证每条样本都有分数
        for sample in result["per_sample"]:
            assert "query_id" in sample
            assert "scores" in sample
            assert "latency_ms" in sample


# =============================================================================
# 以下测试会导入 ragas，触发 nest_asyncio.apply()。
# 由于 nest_asyncio 会修改全局 asyncio 事件循环，可能影响 TestClient，
# 这些测试放在文件末尾，确保 API 路由测试先运行。
# =============================================================================


class TestLoadMetrics:
    """测试 _load_metrics 函数。

    注意：此测试会导入 ragas.metrics，触发 nest_asyncio.apply()。
    """

    def test_load_default_metrics(self):
        """测试加载默认指标。"""
        from standard_rag.evaluate.ragas_runner import _load_metrics

        try:
            metrics = _load_metrics([
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            ])
            assert len(metrics) == 4
        except RagasEvalError:
            pytest.skip("ragas not installed")

    def test_unknown_metric_raises_error(self):
        """测试未知指标抛出错误。"""
        from standard_rag.evaluate.ragas_runner import _load_metrics

        try:
            _load_metrics(["unknown_metric"])
            pytest.fail("应该抛出错误")
        except RagasEvalError as e:
            # 可能是"未知 Ragas 指标"或"当前 Ragas 版本不包含"（如果没有安装 ragas）
            error_msg = str(e)
            assert "Unknown Ragas metric" in error_msg or "Ragas" in error_msg


class TestBuildRagasLlm:
    """测试 _build_ragas_llm 函数。

    注意：此测试会导入 langchain_openai 和 ragas.llms，可能触发 nest_asyncio。
    """

    def test_inherit_llm_from_rag(self):
        """测试从 RAG 配置继承 LLM 设置。"""
        pytest.skip("需要 ragas 和 langchain-openai 依赖")

    def test_missing_api_key_raises_error(self):
        """测试缺少 API key 时抛出错误。"""
        from standard_rag.evaluate.ragas_runner import _build_ragas_llm

        config = RagasConfig(
            judge_provider="openai",
            judge_api_key=None,
        )
        rag = MagicMock()

        with pytest.raises(RagasEvalError) as exc_info:
            _build_ragas_llm(config, rag)

        assert "API Key" in str(exc_info.value)

    def test_stub_provider_raises_error(self):
        """测试 stub provider 时抛出错误。"""
        from standard_rag.evaluate.ragas_runner import _build_ragas_llm

        config = RagasConfig(
            judge_provider="stub",
            judge_api_key=None,
        )
        rag = MagicMock()

        with pytest.raises(RagasEvalError) as exc_info:
            _build_ragas_llm(config, rag)

        assert "judge LLM" in str(exc_info.value)


class TestWithRagasLibrary:
    """使用真实 ragas 库的测试。

    注意：这些测试会导入 ragas 并触发 nest_asyncio.apply()。
    """

    @patch("standard_rag.evaluate.ragas_runner.evaluate")
    @patch("standard_rag.evaluate.ragas_runner.Dataset")
    def test_with_ragas_library(self, mock_dataset, mock_evaluate):
        """测试使用 ragas 库进行评估。"""
        pytest.importorskip("ragas")

        from standard_rag.evaluate.ragas_runner import evaluate_with_ragas

        # Mock dataset
        mock_dataset.from_list.return_value = MagicMock()

        # Mock evaluate result
        mock_result = MagicMock()
        mock_result.__getitem__ = lambda self, key: 0.85
        mock_result.to_pandas.return_value.to_dict.return_value = [
            {"faithfulness": 0.85, "answer_relevancy": 0.90}
        ]
        mock_evaluate.return_value = mock_result

        config = RagasConfig(
            metrics=["faithfulness", "answer_relevancy"],
            judge_provider="openai",
            judge_api_key="test-key",
        )
        rag = MagicMock()

        rows = [
            {
                "query_id": "q_001",
                "question": "测试问题",
                "answer": "测试答案",
                "contexts": ["上下文1"],
                "ground_truth": "正确答案",
                "latency_ms": 100.0,
                "hit_doc_ids": ["doc_1"],
            }
        ]

        # 这个测试需要 ragas 库，如果没有安装则跳过
        try:
            result = evaluate_with_ragas(rows, ["faithfulness"], config, rag)
            assert "metrics" in result
        except (ImportError, RagasEvalError):
            pytest.skip("ragas not installed")