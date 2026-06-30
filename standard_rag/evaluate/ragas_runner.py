"""Ragas-backed answer quality evaluation."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Any, Callable

from standard_rag.config import RagasConfig
from standard_rag.core.types import Query, RetrievalResult
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.sdk import RAGClient

# Exposed for tests and patched in offline unit tests. Keep these imports lazy:
# importing ragas at server startup applies nest_asyncio globally and can break
# uvicorn startup on newer Python/uvicorn combinations.
Dataset = None  # type: ignore
evaluate = None  # type: ignore


RagasEvaluator = Callable[[list[dict[str, Any]], list[str], RagasConfig, RAGClient], dict[str, Any]]


class RagasEvalError(RuntimeError):
    """Raised when Ragas evaluation cannot run."""


@dataclass
class RagasEvalRunner:
    rag: RAGClient
    samples: list[GoldenSample]
    corpus: dict[str, str]
    tenant_id: str
    config: RagasConfig
    top_k: int | None = None
    sample_size: int | None = None
    evaluator: RagasEvaluator | None = None

    def run(self) -> dict[str, Any]:
        limit = self.sample_size or self.config.sample_size
        top_k = self.top_k or self.config.top_k
        selected = self.samples[: max(limit, 1)]

        rows: list[dict[str, Any]] = []
        latencies: list[float] = []
        for sample in selected:
            query = Query(query=sample.query, tenant_id=self.tenant_id, top_k=top_k)
            t0 = time.perf_counter()
            results = self.rag.retriever.retrieve(query)
            answer = self._answer(query, results)
            latency_ms = (time.perf_counter() - t0) * 1000
            latencies.append(latency_ms)

            contexts = [
                (r.chunk.content or "")[: self.config.context_max_chars]
                for r in results[:top_k]
                if r.chunk and r.chunk.content
            ]
            reference = self._reference_text(sample.positive_doc_ids)
            rows.append({
                "query_id": sample.query_id,
                "question": sample.query,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": reference,
                # Ragas 0.2+ canonical field names.
                "user_input": sample.query,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": reference,
                "hit_doc_ids": [r.chunk.doc_id for r in results[:top_k] if r.chunk],
                "latency_ms": round(latency_ms, 2),
            })

        metrics = list(dict.fromkeys(self.config.metrics or []))
        evaluator = self.evaluator or evaluate_with_ragas
        scores = evaluator(rows, metrics, self.config, self.rag)

        latencies.sort()
        p50 = median(latencies) if latencies else 0.0
        p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
        return {
            "benchmark": "",
            "num_samples": len(rows),
            "metrics": scores.get("metrics", {}),
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "per_sample": scores.get("per_sample", []),
        }

    def _answer(self, query: Query, results: list[RetrievalResult]) -> str:
        if self.rag.answerer is None:
            raise RagasEvalError("Ragas evaluation requires an LLM/answerer to generate answers.")
        answer = self.rag.answerer.answer(query, results)
        return answer or ""

    def _reference_text(self, doc_ids: list[str]) -> str:
        parts: list[str] = []
        for doc_id in doc_ids:
            text = self.corpus.get(doc_id)
            if not text and self.rag.meta_store is not None:
                chunks = self.rag.meta_store.list_chunks(doc_id)
                text = "\n".join(c.get("content") or "" for c in chunks[:5])
            if text:
                parts.append(text)
            if sum(len(p) for p in parts) >= self.config.reference_max_chars:
                break
        return "\n\n".join(parts)[: self.config.reference_max_chars]


def evaluate_with_ragas(
    rows: list[dict[str, Any]],
    metric_names: list[str],
    config: RagasConfig,
    rag: RAGClient,
) -> dict[str, Any]:
    if not rows:
        return {"metrics": {}, "per_sample": []}

    dataset_cls, evaluator = _load_ragas_runtime()
    metrics = _load_metrics(metric_names)
    llm = _build_ragas_llm(config, rag)
    embeddings = _build_ragas_embeddings(config, rag) if _metrics_need_embeddings(metric_names) else None
    dataset = dataset_cls.from_list(rows)

    kwargs: dict[str, Any] = {
        "metrics": metrics,
        "llm": llm,
        "raise_exceptions": False,
    }
    if embeddings is not None:
        kwargs["embeddings"] = embeddings
    result = evaluator(dataset, **kwargs)
    normalized = _normalize_result(result, rows, metric_names)
    if metric_names and not normalized["metrics"]:
        retry_kwargs = dict(kwargs)
        retry_kwargs["raise_exceptions"] = True
        try:
            result = evaluator(dataset, **retry_kwargs)
            normalized = _normalize_result(result, rows, metric_names)
        except Exception as e:
            raise RagasEvalError(
                "Ragas evaluation did not produce finite metric scores. "
                "Check judge LLM credentials, model name, and API compatibility."
            ) from e
    if metric_names and not normalized["metrics"]:
        raise RagasEvalError(
            "Ragas evaluation did not produce finite metric scores. "
            "Check judge LLM credentials, model name, and API compatibility."
        )
    return normalized


def _load_ragas_runtime():
    global Dataset, evaluate

    if Dataset is None:
        try:
            from datasets import Dataset as _Dataset  # type: ignore
        except ImportError as e:
            raise RagasEvalError(
                "Ragas dependencies are not installed. Install standard-rag[ragas] "
                "or rebuild the RAGAS Docker image."
            ) from e
        Dataset = _Dataset  # type: ignore

    if evaluate is None:
        try:
            from ragas import evaluate as _evaluate  # type: ignore
        except ImportError as e:
            raise RagasEvalError(
                "Ragas dependencies are not installed. Install standard-rag[ragas] "
                "or rebuild the RAGAS Docker image."
            ) from e
        evaluate = _evaluate  # type: ignore

    if Dataset is None or evaluate is None:
        raise RagasEvalError(
            "Ragas dependencies are not installed. Install standard-rag[ragas] "
            "or rebuild the RAGAS Docker image."
        )
    return Dataset, evaluate


def _load_metrics(metric_names: list[str]):
    try:
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        raise RagasEvalError("Ragas metrics are unavailable. Install standard-rag[ragas].") from e

    available = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    unknown = [m for m in metric_names if m not in available]
    if unknown:
        raise RagasEvalError(f"Unknown Ragas metric(s): {', '.join(unknown)}")
    return [deepcopy(available[m]) for m in metric_names]


def _metrics_need_embeddings(metric_names: list[str]) -> bool:
    return any(name in {"answer_relevancy"} for name in metric_names)


def _resolve_judge_config(config: RagasConfig, rag: RAGClient) -> tuple[str | None, str | None, str | None, str | None]:
    provider = config.judge_provider
    model = config.judge_model
    base_url = config.judge_base_url
    api_key = config.judge_api_key

    if provider == "inherit_llm":
        provider = rag.settings.llm.provider or ""
        model = model or rag.settings.llm.model
        base_url = base_url or rag.settings.llm.base_url
        api_key = api_key or rag.settings.llm.api_key
    return provider, model, base_url, api_key


def _build_ragas_llm(config: RagasConfig, rag: RAGClient):
    provider, model, base_url, api_key = _resolve_judge_config(config, rag)
    if provider in {"", "stub", None}:
        raise RagasEvalError(
            "Ragas evaluation requires a real judge LLM. Configure RAGAS judge settings or the app LLM."
        )
    if not api_key:
        raise RagasEvalError("Ragas judge LLM is missing an API Key.")

    try:
        from langchain_openai import ChatOpenAI
        from ragas.llms import LangchainLLMWrapper
    except ImportError as e:
        raise RagasEvalError("langchain-openai and ragas LLM wrappers are required.") from e

    llm = ChatOpenAI(
        model=model or "gpt-4o-mini",
        api_key=api_key,
        base_url=base_url or "https://api.openai.com/v1",
        temperature=0,
    )
    return LangchainLLMWrapper(llm)


def _build_ragas_embeddings(config: RagasConfig, rag: RAGClient):
    _, _, base_url, api_key = _resolve_judge_config(config, rag)
    if not api_key:
        return None

    model = config.judge_embedding_model or "text-embedding-3-small"
    try:
        from langchain_openai import OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except ImportError:
        return None

    embeddings = OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url or "https://api.openai.com/v1",
    )
    return LangchainEmbeddingsWrapper(embeddings)


def _normalize_result(result, rows: list[dict[str, Any]], metric_names: list[str]) -> dict[str, Any]:
    metrics: dict[str, float] = {}

    # ragas 0.2+ 返回 EvaluationResult 对象，使用 result.scores 获取每条样本分数
    # 平均分数需要从 to_pandas() 结果计算
    try:
        df = result.to_pandas()
        records = df.to_dict(orient="records")
        # 计算每个指标的平均值
        for name in metric_names:
            if name in df.columns:
                values = df[name].dropna()
                if len(values) > 0:
                    avg = float(values.mean())
                    if isfinite(avg):
                        metrics[name] = round(avg, 4)
    except Exception:
        records = []

    per_sample = []
    for row, score_row in zip(rows, records or [{} for _ in rows]):
        sample_scores = {}
        for name in metric_names:
            value = score_row.get(name)
            if value is not None:
                try:
                    value_float = float(value)
                    if isfinite(value_float):
                        sample_scores[name] = round(value_float, 4)
                except (TypeError, ValueError):
                    pass
        per_sample.append({
            "query_id": row["query_id"],
            "query": row["question"],
            "latency_ms": row["latency_ms"],
            "scores": sample_scores,
            "hit_doc_ids": row["hit_doc_ids"],
            "answer": row["answer"][:500],
        })
    return {"metrics": metrics, "per_sample": per_sample}
