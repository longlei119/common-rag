"""StubLLM：不调用真实模型，按规则拼接上下文返回，用于测试与离线 demo。"""

from __future__ import annotations

from standard_rag.core.interfaces import LLM


class StubLLM(LLM):
    """把 prompt 中的 context 原样回显，附"[stub]"标记。"""

    def __init__(self, max_chars: int = 512) -> None:
        self.max_chars = max_chars

    def generate(self, prompt: str, system: str | None = None) -> str:
        snippet = prompt.strip()
        if len(snippet) > self.max_chars:
            snippet = snippet[:self.max_chars] + "..."
        return f"[stub answer] {snippet}"

    def name(self) -> str:
        return "stub"
