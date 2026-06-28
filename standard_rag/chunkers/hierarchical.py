"""父子分块（hierarchical chunking）。

设计文档 §7.2：长文档父子分块，子块检索，父块回填上下文。
策略：先按 parent_size 切父块，每个父块再按 child_size 切子块。
子块 parent_chunk_id 指向父块 chunk_id，检索命中子块时回填父块内容。
"""

from __future__ import annotations

from standard_rag.chunkers.recursive import RecursiveChunker, _estimate_tokens
from standard_rag.core.interfaces import Chunker
from standard_rag.core.types import Chunk, Document


class HierarchicalChunker(Chunker):
    """父子分块：父块大粒度提供上下文，子块小粒度被检索。"""

    def __init__(
        self,
        parent_size: int = 1024,
        child_size: int = 256,
        parent_overlap: int = 0,
        child_overlap: int = 32,
    ):
        assert parent_size > child_size > 0
        self._parent = RecursiveChunker(chunk_size=parent_size, overlap=parent_overlap)
        self._child = RecursiveChunker(chunk_size=child_size, overlap=child_overlap)
        self.parent_size = parent_size
        self.child_size = child_size

    def name(self) -> str:
        return "hierarchical"

    def chunk(self, doc: Document) -> list[Chunk]:
        text = doc.content or ""
        if not text.strip():
            return []
        # 父块切分（借用 RecursiveChunker 的切分逻辑，但需要拿到中间 blocks）
        parent_blocks = self._parent._recursive_split(text, self.parent_size)
        parent_blocks = self._parent._merge(parent_blocks, self.parent_size)

        # 从 source 提取文件名
        import os
        filename = os.path.basename(doc.source) if doc.source else ""

        chunks: list[Chunk] = []
        for pidx, pblock in enumerate(parent_blocks, start=1):
            pblock = pblock.strip()
            if not pblock:
                continue
            # 第一个 chunk 前面加上文件名
            if pidx == 1 and filename:
                pblock = f"【文件名】{filename}\n{pblock}"
            parent_id = f"{doc.doc_id}#P{pidx:03d}"
            chunks.append(Chunk(
                chunk_id=parent_id,
                doc_id=doc.doc_id,
                tenant_id=doc.tenant_id,
                content=pblock,
                tokens=_estimate_tokens(pblock),
                parent_chunk_id=None,
                section=None,
                meta=dict(doc.meta),
                access_groups=list(doc.access_groups),
                is_table=False,
            ))
            # 子块切分
            child_blocks = self._child._recursive_split(pblock, self.child_size)
            child_blocks = self._child._merge(child_blocks, self.child_size)
            for cidx, cblock in enumerate(child_blocks, start=1):
                cblock = cblock.strip()
                if not cblock or cblock == pblock:
                    continue
                chunks.append(Chunk(
                    chunk_id=f"{doc.doc_id}#C{pidx:03d}-{cidx:03d}",
                    doc_id=doc.doc_id,
                    tenant_id=doc.tenant_id,
                    content=cblock,
                    tokens=_estimate_tokens(cblock),
                    parent_chunk_id=parent_id,
                    section=None,
                    meta=dict(doc.meta),
                    access_groups=list(doc.access_groups),
                    is_table=False,
                ))
        return chunks
