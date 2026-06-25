"""答案生成：检索结果 → prompt → LLM 答案。"""

from __future__ import annotations

from standard_rag.core.interfaces import LLM
from standard_rag.core.types import Query, RetrievalResult

_PROMPT_TMPL = """请基于以下检索到的上下文回答问题。若上下文不足以回答，请明确说明。

上下文：
{context}

问题：{query}

回答："""


def build_context(results: list[RetrievalResult], max_chunks: int = 5) -> str:
    parts: list[str] = []
    for i, r in enumerate(results[:max_chunks], start=1):
        src = r.chunk.meta.get("source", r.chunk.doc_id)
        parts.append(f"[{i}] (来源: {src}) {r.chunk.content}")
    return "\n\n".join(parts) if parts else "(无相关上下文)"


class Answerer:
    """检索结果 → LLM 答案。"""

    def __init__(self, llm: LLM, max_context_chunks: int = 5) -> None:
        self.llm = llm
        self.max_context_chunks = max_context_chunks

    def answer(self, query: Query, results: list[RetrievalResult]) -> str:
        context = build_context(results, max_chunks=self.max_context_chunks)
        prompt = _PROMPT_TMPL.format(context=context, query=query.query)
        return self.llm.generate(prompt)
