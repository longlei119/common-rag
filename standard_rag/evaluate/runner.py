"""EvalRunner：跑 golden dataset → 指标聚合 → 报告。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from statistics import median

from standard_rag.core.types import Query, RetrievalResult
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.evaluate.metrics import mrr_at_k, ndcg_at_k, recall_at_k


@dataclass
class EvalReport:
    num_samples: int
    recall_at_5: float
    recall_at_10: float
    ndcg_at_10: float
    mrr_at_10: float
    latency_p50_ms: float
    latency_p95_ms: float
    per_sample: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "num_samples": self.num_samples,
            "recall_at_5": round(self.recall_at_5, 4),
            "recall_at_10": round(self.recall_at_10, 4),
            "ndcg_at_10": round(self.ndcg_at_10, 4),
            "mrr_at_10": round(self.mrr_at_10, 4),
            "latency_p50_ms": round(self.latency_p50_ms, 2),
            "latency_p95_ms": round(self.latency_p95_ms, 2),
            "per_sample": self.per_sample,
        }

    def to_markdown(self) -> str:
        lines = [
            "# 评估报告",
            "",
            f"- 样本数: {self.num_samples}",
            f"- recall_at_5: {self.recall_at_5:.4f}",
            f"- recall_at_10: {self.recall_at_10:.4f}",
            f"- ndcg_at_10: {self.ndcg_at_10:.4f}",
            f"- mrr_at_10: {self.mrr_at_10:.4f}",
            f"- 延迟 P50: {self.latency_p50_ms:.2f} ms",
            f"- 延迟 P95: {self.latency_p95_ms:.2f} ms",
        ]
        return "\n".join(lines)


class EvalRunner:
    """对 retriever 跑 golden dataset，输出 EvalReport。"""

    def __init__(
        self,
        retriever,                       # 需有 retrieve(Query) -> list[RetrievalResult]
        samples: list[GoldenSample],
        top_k: int = 10,
        tenant_id: str = "eval",
    ) -> None:
        self.retriever = retriever
        self.samples = samples
        self.top_k = top_k
        self.tenant_id = tenant_id

    def run(self) -> EvalReport:
        latencies: list[float] = []
        r5_sum = r10_sum = n10_sum = m10_sum = 0.0
        per_sample: list[dict] = []
        for s in self.samples:
            q = Query(query=s.query, tenant_id=self.tenant_id, top_k=self.top_k)
            t0 = time.perf_counter()
            results = self.retriever.retrieve(q)
            dt_ms = (time.perf_counter() - t0) * 1000
            latencies.append(dt_ms)

            r5 = recall_at_k(results, s.positive_doc_ids, k=5)
            r10 = recall_at_k(results, s.positive_doc_ids, k=10)
            n10 = ndcg_at_k(results, s.positive_doc_ids, k=10)
            m10 = mrr_at_k(results, s.positive_doc_ids, k=10)
            r5_sum += r5
            r10_sum += r10
            n10_sum += n10
            m10_sum += m10
            per_sample.append({
                "query_id": s.query_id,
                "query": s.query,
                "latency_ms": round(dt_ms, 2),
                "recall_at_5": round(r5, 4),
                "recall_at_10": round(r10, 4),
                "ndcg_at_10": round(n10, 4),
                "mrr_at_10": round(m10, 4),
                "hit_doc_ids": [r.chunk.doc_id for r in results[:5]],
            })

        n = max(len(self.samples), 1)
        latencies.sort()
        p50 = median(latencies) if latencies else 0.0
        p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
        return EvalReport(
            num_samples=len(self.samples),
            recall_at_5=r5_sum / n,
            recall_at_10=r10_sum / n,
            ndcg_at_10=n10_sum / n,
            mrr_at_10=m10_sum / n,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            per_sample=per_sample,
        )
