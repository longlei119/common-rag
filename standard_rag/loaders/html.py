"""HTML 加载器：剥离标签，保留正文。"""

from __future__ import annotations

import re

from standard_rag.core.interfaces import Loader
from standard_rag.core.types import Document
from standard_rag.loaders.base import _gen_doc_id

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _strip_html(html: str) -> str:
    # 去 script/style
    html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # 块级标签转换行
    html = re.sub(r"</(p|div|li|h[1-6]|tr|br)>", "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    text = _TAG.sub("", html)
    text = _WS.sub(" ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


class HtmlLoader(Loader):
    def supported_mimes(self) -> set[str]:
        return {"text/html", "application/xhtml+xml"}

    def load(self, source: str, tenant_id: str = "default",
             access_groups: list[str] | None = None) -> Document:
        with open(source, "r", encoding="utf-8") as f:
            raw = f.read()
        return Document(
            doc_id=_gen_doc_id(source, raw),
            source=source,
            mime="text/html",
            content=_strip_html(raw),
            meta={"ext": "html"},
            tenant_id=tenant_id,
            access_groups=list(access_groups or []),
        )
