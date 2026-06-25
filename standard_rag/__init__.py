"""standard-rag: 可复用、可嵌入的 Python RAG 内核。"""

from standard_rag.config import Settings
from standard_rag.core.types import Chunk, Document, Query, RetrievalResult
from standard_rag.sdk import RAGClient

__all__ = ["Chunk", "Document", "Query", "RetrievalResult", "RAGClient", "Settings"]
__version__ = "0.1.0"
