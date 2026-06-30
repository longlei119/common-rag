"""Helpers for building retrieval-only text from chunks.

The stored chunk content should stay clean for display and answer context, but
retrieval benefits from indexing nearby metadata such as file names and section
paths.
"""

from __future__ import annotations

from pathlib import Path

from standard_rag.core.types import Chunk


_TITLE_META_KEYS = ("doc_name", "file_name", "filename", "title", "source")


def chunk_search_text(chunk: Chunk) -> str:
    """Return text used for embedding/BM25 indexing.

    This intentionally does not mutate ``chunk.content``. The original content
    remains what callers see in retrieval results.
    """
    parts: list[str] = []
    seen: set[str] = set()

    for key in _TITLE_META_KEYS:
        value = chunk.meta.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        if key == "source":
            text = Path(text).name or text
        if text not in seen:
            parts.append(text)
            seen.add(text)

    if chunk.section:
        section = str(chunk.section).strip()
        if section and section not in seen:
            parts.append(section)
            seen.add(section)

    content = (chunk.content or "").strip()
    if content:
        parts.append(content)

    return "\n\n".join(parts)
