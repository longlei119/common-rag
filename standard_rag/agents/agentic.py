"""AgenticRAG：Router + ReAct + Grader 编排。"""

from __future__ import annotations

import time

from dataclasses import dataclass, field

from standard_rag.agents.grader import Grader
from standard_rag.agents.react import AgentState, ReActAgent
from standard_rag.agents.router import AdaptiveRouter, RouterDecision
from standard_rag.core.interfaces import LLM
from standard_rag.core.types import Query, RetrievalResult
from standard_rag.generation.answerer import Answerer
from standard_rag.retrieval.hybrid import HybridRetriever


@dataclass
class AgenticResult:
    answer: str
    mode: str                           # advanced | agentic
    confidence: float
    results: list[RetrievalResult]
    trace: list[dict] = field(default_factory=list)


class AgenticRAG:
    """双模式编排：advanced 走线性检索+生成；agentic 走 ReAct 循环。"""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        grader: Grader | None = None,
        router: AdaptiveRouter | None = None,
        max_steps: int = 5,
        conf_thresh: float = 0.5,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.grader = grader or Grader()
        self.router = router or AdaptiveRouter()
        self.answerer = Answerer(llm=llm)
        self.max_steps = max_steps
        self.conf_thresh = conf_thresh

    def run(self, query: Query) -> AgenticResult:
        trace: list[dict] = []

        # ① 首次 advanced 检索（用于 Router 判定）
        first_start = time.perf_counter()
        first_results = self.retriever.retrieve(Query(
            query=query.query, tenant_id=query.tenant_id, top_k=query.top_k,
            kb_ids=query.kb_ids, user_groups=query.user_groups,
            filters=query.filters, mode="advanced", use_mmr=query.use_mmr,
        ))
        first_latency = (time.perf_counter() - first_start) * 1000

        # 收集检索 trace
        ret_trace = self.retriever.last_trace
        if ret_trace:
            for s in ret_trace.steps:
                trace.append({
                    "step": s.step,
                    "latency_ms": s.latency_ms,
                    "params": s.params,
                    "input_count": s.input_count,
                    "output_count": s.output_count,
                    "details": s.details,
                })
        trace.append({
            "step": "first_pass",
            "latency_ms": first_latency,
            "hits": len(first_results),
            "cache_hit": ret_trace.cache_hit if ret_trace else False,
        })

        # ② Router 决策
        router_start = time.perf_counter()
        decision: RouterDecision = self.router.decide(query, first_results)
        router_latency = (time.perf_counter() - router_start) * 1000
        trace.append({
            "step": "router",
            "latency_ms": router_latency,
            "mode": decision.mode,
            "reason": decision.reason,
        })

        if decision.mode == "advanced":
            answer = self.answerer.answer(query, first_results)
            # 收集 answerer trace
            for s in self.answerer.last_trace:
                trace.append({
                    "step": s.step,
                    "latency_ms": s.latency_ms,
                    "params": s.params,
                    "input_count": s.input_count,
                    "output_count": s.output_count,
                    "details": s.details,
                })

            grade_start = time.perf_counter()
            grade = self.grader.grade(query.query, first_results)
            grade_latency = (time.perf_counter() - grade_start) * 1000
            trace.append({
                "step": "grader",
                "latency_ms": grade_latency,
                "grade": grade.label,
                "score": grade.score,
            })

            return AgenticResult(
                answer=answer, mode="advanced",
                confidence=grade.score, results=first_results, trace=trace,
            )

        # ③ agentic：走 ReAct
        agent = ReActAgent(
            retriever=self.retriever, llm=self.llm, grader=self.grader,
            max_steps=self.max_steps, conf_thresh=self.conf_thresh,
        )
        state: AgentState = agent.run(query)
        trace.append({"step": "react", "steps": [
            {"action": s.action, "detail": s.detail, "confidence": s.confidence}
            for s in state.steps
        ]})
        return AgenticResult(
            answer=state.answer or "", mode="agentic",
            confidence=state.confidence, results=state.context, trace=trace,
        )