"""基础文本加载器。"""

from __future__ import annotations

import hashlib
import uuid

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document


def _gen_doc_id(source: str, content: str) -> str:
    h = hashlib.sha1(f"{source}|{content[:128]}".encode("utf-8")).hexdigest()[:12]
    return f"doc_{h}"


class TextLoader(Loader):
    """读取纯文本文件。"""

    def supported_mimes(self) -> set[str]:
        return {"text/plain"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        with open(source, "r", encoding="utf-8") as f:
            content = f.read()
        return Document(
            doc_id=_gen_doc_id(source, content),
            source=source,
            mime="text/plain",
            content=content,
            meta={"ext": source.rsplit(".", 1)[-1].lower() if "." in source else ""},
            tenant_id=tenant_id,
            access_groups=list(access_groups or []),
        )
