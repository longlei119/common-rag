"""Ragas-backed answer quality evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from statistics import median
from typing import Any, Callable

from standard_rag.config import RagasConfig
from standard_rag.core.types import Query, RetrievalResult
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.sdk import RAGClient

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
                "user_input": sample.query,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": reference,
                "hit_doc_ids": [r.chunk.doc_id for r in results[:top_k]],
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
            raise RagasEvalError("Ragas 评估需要先配置 LLM，用于生成待评估答案。")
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
    try:
        from datasets import Dataset
        from ragas import evaluate
    except ImportError as e:
        raise RagasEvalError(
            "未安装 Ragas 依赖；请安装 ragas、datasets、langchain-openai，或重建 Docker 镜像。"
        ) from e

    metrics = _load_metrics(metric_names)
    llm = _build_ragas_llm(config, rag)
    dataset = Dataset.from_list(rows)
    result = evaluate(dataset, metrics=metrics, llm=llm, raise_exceptions=False)
    return _normalize_result(result, rows, metric_names)


def _load_metrics(metric_names: list[str]):
    try:
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        raise RagasEvalError("当前 Ragas 版本不包含所需默认指标。") from e

    available = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    unknown = [m for m in metric_names if m not in available]
    if unknown:
        raise RagasEvalError(f"未知 Ragas 指标: {', '.join(unknown)}")
    return [available[m] for m in metric_names]


def _build_ragas_llm(config: RagasConfig, rag: RAGClient):
    provider = config.judge_provider
    model = config.judge_model
    base_url = config.judge_base_url
    api_key = config.judge_api_key

    if provider == "inherit_llm":
        provider = rag.settings.llm.provider or ""
        model = model or rag.settings.llm.model
        base_url = base_url or rag.settings.llm.base_url
        api_key = api_key or rag.settings.llm.api_key

    if provider in {"", "stub", None}:
        raise RagasEvalError("Ragas 评估需要真实 judge LLM；请在配置管理中设置 Ragas Judge 或 LLM。")
    if not api_key:
        raise RagasEvalError("Ragas judge LLM 缺少 API Key。")

    try:
        from langchain_openai import ChatOpenAI
        from ragas.llms import LangchainLLMWrapper
    except ImportError as e:
        raise RagasEvalError("未安装 langchain-openai 或 Ragas LLM wrapper。") from e

    llm = ChatOpenAI(
        model=model or "gpt-4o-mini",
        api_key=api_key,
        base_url=base_url or "https://api.openai.com/v1",
        temperature=0,
    )
    return LangchainLLMWrapper(llm)


def _normalize_result(result, rows: list[dict[str, Any]], metric_names: list[str]) -> dict[str, Any]:
    metrics: dict[str, float] = {}
    for name in metric_names:
        try:
            metrics[name] = round(float(result[name]), 4)
        except Exception:
            continue

    per_sample = []
    try:
        records = result.to_pandas().to_dict(orient="records")
    except Exception:
        records = []
    for row, score_row in zip(rows, records or [{} for _ in rows]):
        sample_scores = {}
        for name in metric_names:
            value = score_row.get(name)
            if value is not None:
                try:
                    sample_scores[name] = round(float(value), 4)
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
