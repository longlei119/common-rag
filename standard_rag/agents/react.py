"""ReAct Agent：think / act / observe 循环 + Corrective RAG 三态分支。

设计文档 §9.2 ReAct 循环 + §9.3 自我纠错：
- grader 三态：relevant / ambiguous / irrelevant
- relevant → 直接 generate
- ambiguous → 改写 query 重检索（最多 N 次）
- irrelevant → 若重检仍 irrelevant，则拒绝回答（不强行生成无依据答案）
"""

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

_REFUSE_TMPL = "无法回答：检索到的上下文与问题无关（{attempts} 次检索均无相关结果）。请尝试改写问题或补充上下文。"


@dataclass
class AgentStep:
    action: str               # retrieve | rewrite | generate | refuse
    detail: str
    confidence: float = 0.0


@dataclass
class AgentState:
    query: Query
    context: list[RetrievalResult] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    confidence: float = 0.0
    answer: str | None = None
    refused: bool = False


class ReActAgent:
    """单轮 ReAct + Corrective：retrieve → grade → 三态分支。"""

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
        consecutive_irrelevant = 0

        while attempts < self.max_steps:
            attempts += 1
            # ① Act: retrieve
            results = self.retriever.retrieve(Query(
                query=refined, tenant_id=query.tenant_id,
                top_k=query.top_k, kb_ids=query.kb_ids,
                user_groups=query.user_groups, filters=query.filters,
                mode="advanced", use_mmr=query.use_mmr,
            ))
            state.context.extend(results)
            # ② Observe: grade
            grade = self.grader.grade(query.query, results)
            state.steps.append(AgentStep(
                action="retrieve",
                detail=f"refined={refined!r} → {len(results)} hits, grade={grade.label}({grade.score:.2f})",
                confidence=grade.score,
            ))
            state.confidence = grade.score

            # ③ 满足置信阈值（无论 label）→ 直接生成
            if grade.score >= self.conf_thresh:
                answer = self._generate(query, state.context)
                state.answer = answer
                state.steps.append(AgentStep(
                    action="generate",
                    detail=f"grade={grade.label}({grade.score:.2f})≥阈值 {self.conf_thresh}，基于 {len(state.context)} 条上下文生成答案",
                ))
                return state

            # ④ Corrective 三态分支（未达阈值时）
            if grade.label == "relevant":
                # 标记 relevant 但分数未达阈值（罕见，分数边界）→ 生成
                answer = self._generate(query, state.context)
                state.answer = answer
                state.steps.append(AgentStep(
                    action="generate",
                    detail=f"grade=relevant，基于 {len(state.context)} 条上下文生成答案",
                ))
                return state

            if grade.label == "ambiguous":
                # 模糊 → 改写重检索
                consecutive_irrelevant = 0
                refined = self._rewrite(query.query, refined)
                state.steps.append(AgentStep(
                    action="rewrite",
                    detail=f"grade=ambiguous，改写查询: {refined}",
                ))
                continue

            # grade.label == "irrelevant"
            consecutive_irrelevant += 1
            # 重检一次（用改写后的 query），若仍 irrelevant 则拒绝
            if attempts >= self.max_steps or consecutive_irrelevant >= 2:
                state.refused = True
                state.answer = _REFUSE_TMPL.format(attempts=attempts)
                state.steps.append(AgentStep(
                    action="refuse",
                    detail=f"grade=irrelevant（连续 {consecutive_irrelevant} 次），拒绝回答",
                ))
                return state
            # 否则改写后重试
            refined = self._rewrite(query.query, refined)
            state.steps.append(AgentStep(
                action="rewrite",
                detail=f"grade=irrelevant，改写查询重试: {refined}",
            ))

        # 达到 max_steps 仍未 relevant：根据最后一次 grade 决策
        if state.confidence >= self.conf_thresh:
            answer = self._generate(query, state.context)
            state.answer = answer
            state.steps.append(AgentStep(action="generate", detail=f"达到 max_steps，按置信 {state.confidence:.2f} 生成"))
        else:
            state.refused = True
            state.answer = _REFUSE_TMPL.format(attempts=attempts)
            state.steps.append(AgentStep(action="refuse", detail="达到 max_steps 且置信不足，拒绝回答"))
        return state

    def _rewrite(self, original: str, current: str) -> str:
        """改写策略：追加'详细 说明'关键词。

        v2 接 LLM 改写；当前用简单关键词策略。
        """
        if "详细" in current:
            return f"{original} 相关 定义 例子"
        return f"{original} 详细 说明"

    def _generate(self, query: Query, results: list[RetrievalResult]) -> str:
        context = build_context(results, max_chunks=5)
        prompt = _PROMPT_TMPL.format(context=context, query=query.query)
        return self.llm.generate(prompt)
