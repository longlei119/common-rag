"""组件抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from standard_rag.core.types import Chunk, Document, Query, RetrievalResult


class Loader(ABC):
    """文档解析器：把文件转为 Document（纯文本 + 元数据）。"""

    @abstractmethod
    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document: ...

    @abstractmethod
    def supported_mimes(self) -> set[str]: ...


class Chunker(ABC):
    """切分器：把 Document 切成 Chunk 列表。"""

    @abstractmethod
    def chunk(self, doc: Document) -> list[Chunk]: ...

    @abstractmethod
    def name(self) -> str: ...


class Embedder(ABC):
    """向量化模型。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def name(self) -> str: ...


class VectorStore(ABC):
    """向量库。"""

    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query_vec: list[float], top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def delete_by_doc(self, doc_id: str) -> int: ...

    def get_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        """按 chunk_id 批量取 Chunk。默认实现返回空，子类可覆写。

        语义缓存命中时用此方法回填 chunk 内容。
        """
        return []


class KeywordStore(ABC):
    """关键词倒排检索。"""

    @abstractmethod
    def upsert(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def search(self, query: str, top_k: int,
               filters: dict | None = None) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def delete_by_doc(self, doc_id: str) -> int: ...


class Reranker(ABC):
    """重排器。"""

    @abstractmethod
    def rerank(self, query: str, chunks: list[Chunk],
               top_k: int) -> list[tuple[Chunk, float]]: ...


class LLM(ABC):
    """LLM 抽象。"""

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str: ...


class Retriever(ABC):
    """混合检索编排。"""

    @abstractmethod
    def retrieve(self, query: Query) -> list[RetrievalResult]: ...
