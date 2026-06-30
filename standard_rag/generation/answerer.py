"""答案生成：检索结果 → prompt → LLM 答案。"""

from __future__ import annotations

import time

from standard_rag.core.interfaces import LLM
from standard_rag.core.types import Query, RetrievalResult, TraceStep

_PROMPT_TMPL = """请基于以下检索到的上下文回答问题。若上下文不足以回答，请明确说明。

在回答时，请标注引用来源，格式为 [1]、[2] 等，对应上下文中的编号。

上下文：
{context}

问题：{query}

回答（请标注来源引用）："""


def build_context(results: list[RetrievalResult], max_chunks: int = 5) -> str:
    parts: list[str] = []
    for i, r in enumerate(results[:max_chunks], start=1):
        src = r.chunk.meta.get("source", r.chunk.doc_id)
        section = (r.chunk.section or "").strip()
        section_text = f", section: {section}" if section else ""
        parts.append(f"[{i}] (source: {src}{section_text}) {r.chunk.content}")
    return "\n\n".join(parts) if parts else "(无相关上下文)"


class Answerer:
    """检索结果 → LLM 答案。"""

    def __init__(self, llm: LLM, max_context_chunks: int = 5) -> None:
        self.llm = llm
        self.max_context_chunks = max_context_chunks
        self.last_trace: list[TraceStep] = []

    def answer(self, query: Query, results: list[RetrievalResult]) -> str:
        self.last_trace = []

        # 构建 context
        ctx_start = time.perf_counter()
        context = build_context(results, max_chunks=self.max_context_chunks)
        ctx_latency = (time.perf_counter() - ctx_start) * 1000
        self.last_trace.append(TraceStep(
            step="build_context",
            latency_ms=ctx_latency,
            params={"max_chunks": self.max_context_chunks},
            input_count=len(results),
            output_count=min(len(results), self.max_context_chunks),
            details={"context_len": len(context)},
        ))

        # 构建 prompt
        prompt = _PROMPT_TMPL.format(context=context, query=query.query)
        prompt_len = len(prompt)

        # LLM 生成
        llm_start = time.perf_counter()
        answer = self.llm.generate(prompt)
        llm_latency = (time.perf_counter() - llm_start) * 1000
        self.last_trace.append(TraceStep(
            step="llm_generate",
            latency_ms=llm_latency,
            params={"model": self.llm.name()},
            input_count=1,
            output_count=1,
            details={"prompt_len": prompt_len, "answer_len": len(answer)},
        ))

        return answer
