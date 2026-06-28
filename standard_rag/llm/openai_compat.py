"""OpenAI 兼容 LLM（也支持 Anthropic 格式）。"""

from __future__ import annotations

from typing import Any

import httpx

from standard_rag.core.interfaces import LLM


class OpenAICompatLLM(LLM):
    """OpenAI 兼容 API (支持 OpenAI、vLLM、Ollama、Anthropic 等)。"""

    def __init__(
        self,
        model: str = "gpt-4",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        # 检测是否是 Anthropic 格式
        self._is_anthropic = "/anthropic" in base_url

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.api_key:
            return "[错误] 未配置 API Key，请在配置页面填写"

        try:
            if self._is_anthropic:
                return self._call_anthropic(prompt, **kwargs)
            else:
                return self._call_openai(prompt, **kwargs)
        except Exception as e:
            return f"[错误] {str(e)}"

    def _call_anthropic(self, prompt: str, **kwargs: Any) -> str:
        """Anthropic 格式 API 调用。"""
        resp = httpx.post(
            f"{self.base_url}/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": kwargs.get("max_tokens", 2048),
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60.0,
        )
        if resp.status_code != 200:
            return f"[API 错误] {resp.status_code}: {resp.text[:200]}"
        data = resp.json()
        # Anthropic 格式: content 是数组
        content = data.get("content", [])
        if content and isinstance(content, list):
            return content[0].get("text", "")
        return str(content)

    def _call_openai(self, prompt: str, **kwargs: Any) -> str:
        """OpenAI 格式 API 调用。"""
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

    def name(self) -> str:
        return f"openai_compat:{self.model}"
