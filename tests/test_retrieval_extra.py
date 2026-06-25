"""retrieval 扩展测试：reranker + mmr 独立模块 + filters 同源限流。"""

from __future__ import annotations

import pytest

from standard_rag.core.types import Chunk, Query
from standard_rag.retrieval.filters import build_filters, apply_same_doc_limit
from standard_rag.retrieval.mmr import mmr
from standard_rag.retrieval.reranker import TokenOverlapReranker, Reranker


def _chunk(cid: str, doc_id: str, content: str = "hello world") -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id=doc_id, tenant_id="t1", content=content,
    )


# ===== mmr 独立模块 =====
def test_mmr_returns_subset():
    chunks = [_chunk(f"c{i}", "d1", f"content {i}") for i in range(5)]
    scores = {c.chunk_id: 1.0 - i * 0.1 for i, c in enumerate(chunks)}
    out = mmr(chunks, scores, top_k=3, lambda_=0.5)
    assert len(out) == 3
    assert {c.chunk_id for c in out}.issubset({c.chunk_id for c in chunks})


def test_mmr_empty():
    assert mmr([], {}, top_k=3) == []


# ===== filters 同源限流 =====
def test_build_filters_tenant_and_groups():
    q = Query(query="x", tenant_id="t1", user_groups=["g1", "g2"],
              kb_ids=["kb_1"], filters={"foo": "bar"})
    f = build_filters(q)
    assert f["tenant_id"] == "t1"
    assert f["access_groups"] == ["g1", "g2"]
    assert f["kb_id"] == "kb_1"
    assert f["foo"] == "bar"


def test_same_doc_limit():
    """同 doc 最多 N 条。"""
    chunks = [
        _chunk("c1", "d1"), _chunk("c2", "d1"), _chunk("c3", "d1"),
        _chunk("c4", "d2"), _chunk("c5", "d2"),
    ]
    out = apply_same_doc_limit(chunks, max_per_doc=2)
    # d1 最多 2 条，d2 最多 2 条
    doc_counts: dict[str, int] = {}
    for c in out:
        doc_counts[c.doc_id] = doc_counts.get(c.doc_id, 0) + 1
    assert doc_counts.get("d1", 0) <= 2
    assert doc_counts.get("d2", 0) <= 2
    assert len(out) == 4


def test_same_doc_limit_preserves_order():
    """限流时保留前端结果顺序。"""
    chunks = [_chunk("c1", "d1"), _chunk("c2", "d1"), _chunk("c3", "d2")]
    out = apply_same_doc_limit(chunks, max_per_doc=1)
    assert [c.chunk_id for c in out] == ["c1", "c3"]


# ===== reranker =====
def test_token_overlap_reranker():
    """兜底 reranker：基于 token overlap 重排。"""
    r = TokenOverlapReranker()
    assert isinstance(r, Reranker)
    chunks = [
        _chunk("c1", "d1", "RAG 检索增强生成"),
        _chunk("c2", "d1", "完全无关内容"),
        _chunk("c3", "d2", "RAG 是检索增强"),
    ]
    out = r.rerank("什么是 RAG", chunks, top_k=2)
    assert len(out) == 2
    # c1/c3 含 RAG，应排在 c2 前面
    top_ids = {c.chunk_id for c, _ in out}
    assert "c2" not in top_ids


def test_bge_reranker_lazy_import_error():
    """bge reranker 未安装 sentence-transformers 时抛清晰错误。"""
    try:
        import sentence_transformers  # noqa: F401
        pytest.skip("sentence-transformers 已安装")
    except ImportError:
        from standard_rag.retrieval.reranker import BgeReranker
        with pytest.raises(ImportError, match="sentence-transformers"):
            BgeReranker()


# ===== reranker 分数接入 MMR =====

def test_reranker_scores_used_in_mmr_when_enabled():
    """HybridRetriever 启用 reranker 时，MMR 与最终 score 应使用 rerank_scores。"""
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
    from standard_rag.core.types import Document
    from standard_rag.ingest.pipeline import IngestPipeline

    # 用一个会反转顺序的 FakeReranker：score = 1 - fused
    class ReverseReranker(Reranker):
        def rerank(self, query, chunks, top_k=10):
            # 按 chunk_id 倒序赋分（与 fused 反向）
            ranked = sorted(chunks, key=lambda c: c.chunk_id, reverse=True)
            return [(c, 1.0 - i * 0.1) for i, c in enumerate(ranked[:top_k])]

    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    pipe = IngestPipeline(emb, vs, bm)
    for i in range(6):
        pipe.ingest_document(Document(
            doc_id=f"d{i}", source=f"x://{i}", mime="text/plain",
            content=f"文档 {i} 检索 增强 生成", tenant_id="t1",
        ))
    retriever = HybridRetriever(
        emb, vs, bm, use_mmr=True, reranker=ReverseReranker(), max_per_doc=10,
    )
    q = Query(query="检索 增强 生成", tenant_id="t1", top_k=3)
    results = retriever.retrieve(q)
    assert len(results) <= 3
    # 启用 reranker 时，最终 score 应等于 rerank score 而非 fused
    for r in results:
        assert r.scores["rerank"] > 0.0
        # 主 score 应该是 rerank 分数（不是 fused）
        assert r.score == r.scores["rerank"]


def test_no_reranker_uses_fused_score():
    """未启用 reranker 时，最终 score 仍是 fused。"""
    from standard_rag.embedders.hashing import HashingEmbedder
    from standard_rag.retrieval.hybrid import HybridRetriever
    from standard_rag.stores.vector.inmemory import InMemoryVectorStore
    from standard_rag.stores.keyword.bm25 import InMemoryBM25Store
    from standard_rag.core.types import Document
    from standard_rag.ingest.pipeline import IngestPipeline

    emb = HashingEmbedder(dim=64)
    vs = InMemoryVectorStore()
    bm = InMemoryBM25Store()
    pipe = IngestPipeline(emb, vs, bm)
    pipe.ingest_document(Document(
        doc_id="d1", source="x://1", mime="text/plain",
        content="检索 增强 生成 文档", tenant_id="t1",
    ))
    retriever = HybridRetriever(emb, vs, bm, use_mmr=True, reranker=None)
    q = Query(query="检索 增强", tenant_id="t1", top_k=3)
    results = retriever.retrieve(q)
    for r in results:
        assert r.score == r.scores["fused"]
        assert r.scores["rerank"] == 0.0
