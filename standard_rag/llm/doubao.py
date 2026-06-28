"""Doubao LLM (火山引擎)。"""

from __future__ import annotations

from typing import Any

import httpx

from standard_rag.core.interfaces import LLM


class DoubaoLLM(LLM):
    """豆包大模型 API (火山引擎)。"""

    def __init__(
        self,
        model: str = "doubao-pro-32k",
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.api_key:
            return "[错误] 未配置 API Key，请在配置页面填写"

        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": kwargs.get("max_tokens", 2048),
                    "temperature": kwargs.get("temperature", 0.7),
                },
                timeout=60.0,
            )
            if resp.status_code != 200:
                return f"[API 错误] {resp.status_code}: {resp.text[:200]}"
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[错误] {str(e)}"

    def name(self) -> str:
        return f"doubao:{self.model}"
