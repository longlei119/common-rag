"""代码 loader：按扩展名识别语言，读取文本。"""

from __future__ import annotations

import os

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id

_EXT_LANG = {
    "py": "python",
    "js": "javascript", "mjs": "javascript", "cjs": "javascript",
    "ts": "typescript", "tsx": "typescript", "jsx": "javascript",
    "java": "java",
    "go": "go",
    "rs": "rust",
    "c": "c", "h": "c",
    "cpp": "cpp", "cc": "cpp", "cxx": "cpp", "hpp": "cpp",
    "cs": "csharp",
    "rb": "ruby",
    "php": "php",
    "sh": "bash", "bash": "bash",
    "sql": "sql",
}

_MIME_LANG = {
    "python": "text/x-python",
    "javascript": "text/javascript",
    "typescript": "text/typescript",
    "java": "text/x-java",
    "go": "text/x-go",
    "rust": "text/x-rust",
    "c": "text/x-c",
    "cpp": "text/x-c++",
    "csharp": "text/x-csharp",
    "ruby": "text/x-ruby",
    "php": "text/x-php",
    "bash": "text/x-shellscript",
    "sql": "application/sql",
}


def detect_language(source: str) -> str | None:
    ext = os.path.splitext(source)[1].lstrip(".").lower()
    return _EXT_LANG.get(ext)


class CodeLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return set(_MIME_LANG.values())

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        lang = detect_language(source) or "plain"
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return Document(
            doc_id=_gen_doc_id(source, content),
            source=source,
            mime=_MIME_LANG.get(lang, "text/plain"),
            content=content,
            meta={"ext": os.path.splitext(source)[1].lstrip(".").lower(),
                  "language": lang},
            tenant_id=tenant_id,
            access_groups=list(access_groups or []),
        )
