"""Doubao 多模态 Embedding API。

使用火山引擎 Doubao 的 multimodal embedding API。
"""

from __future__ import annotations

import concurrent.futures
import httpx

from standard_rag.core.interfaces import Embedder


class DoubaoEmbedder(Embedder):
    """Doubao 多模态 Embedding API。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        model: str = "doubao-embedding-vision-251215",
        concurrency: int = 10,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.concurrency = concurrency
        self._dim = 2048

    def _embed_one(self, text: str, client: httpx.Client) -> list[float]:
        """单个文本的 embedding。"""
        resp = client.post(
            f"{self.base_url}/embeddings/multimodal",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "encoding_format": "float",
                "input": [{"type": "text", "text": text}],
            },
            timeout=60.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Embedding API 失败: {resp.status_code} {resp.text}")
        return resp.json()["data"]["embedding"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量生成向量（并发调用）。"""
        if not texts:
            return []
        if len(texts) == 1:
            with httpx.Client(timeout=60) as client:
                return [self._embed_one(texts[0], client)]

        results = [None] * len(texts)
        with httpx.Client(timeout=60) as client:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                futures = {executor.submit(self._embed_one, text, client): i for i, text in enumerate(texts)}
                for future in concurrent.futures.as_completed(futures):
                    idx = futures[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        raise RuntimeError(f"Embedding 第 {idx} 个文本失败: {e}") from e
        return results

    def dim(self) -> int:
        return self._dim

    def name(self) -> str:
        return "doubao"
