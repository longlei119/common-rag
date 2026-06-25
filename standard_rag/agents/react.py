"""ReAct Agent：think / act / observe 循环。"""

from __future__ import annotations

from dataclasses import dataclass, field

from standard_rag.agents.grader import Grader
from standard_rag.core.interfaces import LLM
from standard_rag.core.types import Query, RetrievalResult
from standard_rag.generation.answerer import build_context
from standard_rag.retrieval.hybrid import HybridRetriever

_PROMPT_TMPL = """请基于以下检索到的上下文回答问题。若上下文不足以回答，请明确说明。

上下文：
{context}

问题：{query}

回答："""


@dataclass
class AgentStep:
    action: str               # retrieve | generate | done
    detail: str
    confidence: float = 0.0


@dataclass
class AgentState:
    query: Query
    context: list[RetrievalResult] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    confidence: float = 0.0
    answer: str | None = None


class ReActAgent:
    """单轮 ReAct：retrieve → grade → (满足阈值则 generate，否则最多重试 N 次)。"""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        grader: Grader,
        max_steps: int = 5,
        conf_thresh: float = 0.5,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.grader = grader
        self.max_steps = max_steps
        self.conf_thresh = conf_thresh

    def run(self, query: Query) -> AgentState:
        state = AgentState(query=query)
        attempts = 0
        refined = query.query
        while attempts < self.max_steps:
            attempts += 1
            # ① Act: retrieve
            results = self.retriever.retrieve(Query(
                query=refined, tenant_id=query.tenant_id,
                top_k=query.top_k, kb_ids=query.kb_ids,
                user_groups=query.user_groups, filters=query.filters,
                mode="advanced",
            ))
            state.context.extend(results)
            # ② Observe: grade
            grade = self.grader.grade(query.query, results)
            state.steps.append(AgentStep(
                action="retrieve", detail=f"refined={refined!r} → {len(results)} hits, grade={grade.label}({grade.score:.2f})",
                confidence=grade.score,
            ))
            state.confidence = grade.score
            # ③ 满足置信 → 生成答案
            if grade.score >= self.conf_thresh or attempts >= self.max_steps:
                answer = self._generate(query, state.context)
                state.answer = answer
                state.steps.append(AgentStep(action="generate", detail=f"基于 {len(state.context)} 条上下文生成答案"))
                return state
            # ④ 否则改写 query（简单策略：追加"详细"关键词），重试
            refined = f"{query.query} 详细 说明"
            state.steps.append(AgentStep(action="rewrite", detail=f"改写查询: {refined}"))
        return state

    def _generate(self, query: Query, results: list[RetrievalResult]) -> str:
        context = build_context(results, max_chunks=5)
        prompt = _PROMPT_TMPL.format(context=context, query=query.query)
        return self.llm.generate(prompt)
