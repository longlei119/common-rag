"""AgenticRAG：Router + ReAct + Grader 编排。"""

from __future__ import annotations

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
        # ① 首次 advanced 检索（用于 Router 判定）
        first_results = self.retriever.retrieve(Query(
            query=query.query, tenant_id=query.tenant_id, top_k=query.top_k,
            kb_ids=query.kb_ids, user_groups=query.user_groups,
            filters=query.filters, mode="advanced", use_mmr=query.use_mmr,
        ))

        # ② Router 决策
        decision: RouterDecision = self.router.decide(query, first_results)
        trace: list[dict] = [
            {"step": "first_pass", "hits": len(first_results)},
            {"step": "router", "mode": decision.mode, "reason": decision.reason},
        ]

        if decision.mode == "advanced":
            answer = self.answerer.answer(query, first_results)
            grade = self.grader.grade(query.query, first_results)
            trace.append({"step": "generate", "grade": grade.label, "score": grade.score})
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
