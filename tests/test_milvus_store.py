"""MilvusVectorStore 测试。

未起 Milvus 服务时，用 mock client 测试接口逻辑；
未装 pymilvus 时，构造抛 ImportError。
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymilvus")

from standard_rag.core.types import Chunk
from standard_rag.stores.vector.milvus import (
    MilvusVectorStore,
    _build_expr,
    _distance_to_score,
    _entity_to_chunk,
    _jsonable,
)


# ---- 纯函数测试 ----

def test_build_expr_empty():
    assert _build_expr(None) == ""
    assert _build_expr({}) == ""


def test_build_expr_tenant_and_doc():
    expr = _build_expr({"tenant_id": "t1", "doc_id": "d1"})
    assert 'tenant_id == "t1"' in expr
    assert 'doc_id == "d1"' in expr
    assert " and " in expr


def test_build_expr_access_groups():
    expr = _build_expr({"access_groups": ["g1", "g2"]})
    assert "ARRAY_CONTAINS(access_groups, \"g1\")" in expr
    assert "ARRAY_CONTAINS(access_groups, \"g2\")" in expr
    assert " or " in expr


def test_distance_to_score_cosine():
    assert _distance_to_score(0.9, "COSINE") == 0.9
    assert _distance_to_score(0.0, "COSINE") == 0.0


def test_distance_to_score_l2():
    # L2: 1/(1+d)
    assert _distance_to_score(0.0, "L2") == 1.0
    assert abs(_distance_to_score(1.0, "L2") - 0.5) < 1e-6


def test_jsonable_handles_non_serializable():
    class Foo:
        pass
    out = _jsonable({"x": Foo()})
    assert isinstance(out["x"], str)


def test_entity_to_chunk():
    e = {
        "chunk_id": "c1", "doc_id": "d1", "tenant_id": "t1",
        "content": "hello", "section": "s1", "meta": {"k": "v"},
        "access_groups": ["g1"],
    }
    c = _entity_to_chunk(e)
    assert isinstance(c, Chunk)
    assert c.chunk_id == "c1"
    assert c.doc_id == "d1"
    assert c.content == "hello"
    assert c.access_groups == ["g1"]


# ---- 接口逻辑测试（mock client，不需要 Milvus 服务）----

class _FakeClient:
    """模拟 MilvusClient，记录调用并返回可控结果。"""

    def __init__(self, **kwargs):
        self.calls: list[tuple] = []
        self._data: dict[str, dict] = {}  # chunk_id -> entity
        self._has_collection = False
        self.raise_on_search = False

    def has_collection(self, name):
        return self._has_collection

    def create_schema(self, **kwargs):
        class _S:
            def add_field(self, *a, **k): pass
        return _S()

    def prepare_index_params(self):
        class _I:
            def add_index(self, *a, **k): pass
        return _I()

    def create_collection(self, **kwargs):
        self._has_collection = True

    def upsert(self, *, collection_name, data):
        for row in data:
            self._data[row["chunk_id"]] = row
        self.calls.append(("upsert", len(data)))

    def search(self, *, collection_name, data, limit, filter="", output_fields=None):
        self.calls.append(("search", filter, limit))
        if self.raise_on_search:
            raise RuntimeError("milvus search failed")
        # 返回 top results（按 chunk_id 顺序）
        hits = []
        for cid, entity in list(self._data.items())[:limit]:
            hits.append({"entity": {**entity}, "distance": 0.9})
        return [hits]

    def query(self, *, collection_name, filter, output_fields=None):
        self.calls.append(("query", filter))
        # 简单匹配 doc_id
        if "doc_id ==" in filter:
            import re
            m = re.search(r'doc_id == "([^"]+)"', filter)
            if m:
                return [{"chunk_id": e["chunk_id"]} for e in self._data.values() if e["doc_id"] == m.group(1)]
        if "chunk_id in" in filter:
            import re
            ids = re.findall(r'"([^"]+)"', filter.split("in")[1])
            return [self._data[cid] for cid in ids if cid in self._data]
        return []

    def delete(self, *, collection_name, filter):
        import re
        m = re.search(r'doc_id == "([^"]+)"', filter)
        if m:
            before = len(self._data)
            self._data = {k: v for k, v in self._data.items() if v["doc_id"] != m.group(1)}
            self.calls.append(("delete", m.group(1), before - len(self._data)))


def test_milvus_upsert_and_search(monkeypatch):
    """upsert 写入 → search 读回，验证数据流。"""
    from standard_rag.stores.vector import milvus as mod

    fake = _FakeClient()
    monkeypatch.setattr(mod, "_MilvusClient", lambda **kw: fake)
    monkeypatch.setattr(mod, "_PYMILVUS_AVAILABLE", True)

    store = mod.MilvusVectorStore(uri="localhost:19530", dim=8)
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", tenant_id="t1", content="hello"),
        Chunk(chunk_id="c2", doc_id="d1", tenant_id="t1", content="world"),
    ]
    vectors = [[0.1] * 8, [0.2] * 8]
    store.upsert(chunks, vectors)
    assert len(fake._data) == 2

    # search
    results = store.search([0.1] * 8, top_k=2)
    assert len(results) == 2
    assert results[0][1] == 0.9  # cosine distance 0.9 → score 0.9


def test_milvus_search_with_filters(monkeypatch):
    from standard_rag.stores.vector import milvus as mod
    fake = _FakeClient()
    monkeypatch.setattr(mod, "_MilvusClient", lambda **kw: fake)
    monkeypatch.setattr(mod, "_PYMILVUS_AVAILABLE", True)
    store = mod.MilvusVectorStore(uri="localhost:19530", dim=8)

    results = store.search([0.1] * 8, top_k=5, filters={"tenant_id": "t1"})
    # 验证 filter 表达式被传给 client
    search_calls = [c for c in fake.calls if c[0] == "search"]
    assert any('tenant_id == "t1"' in c[1] for c in search_calls)


def test_milvus_search_error_returns_empty(monkeypatch):
    from standard_rag.stores.vector import milvus as mod
    fake = _FakeClient()
    fake.raise_on_search = True
    monkeypatch.setattr(mod, "_MilvusClient", lambda **kw: fake)
    monkeypatch.setattr(mod, "_PYMILVUS_AVAILABLE", True)
    store = mod.MilvusVectorStore(uri="localhost:19530", dim=8)

    assert store.search([0.1] * 8, top_k=5, filters={"tenant_id": "default"}) == []


def test_milvus_delete_by_doc(monkeypatch):
    from standard_rag.stores.vector import milvus as mod
    fake = _FakeClient()
    monkeypatch.setattr(mod, "_MilvusClient", lambda **kw: fake)
    monkeypatch.setattr(mod, "_PYMILVUS_AVAILABLE", True)
    store = mod.MilvusVectorStore(uri="localhost:19530", dim=8)

    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", tenant_id="t1", content="a"),
        Chunk(chunk_id="c2", doc_id="d2", tenant_id="t1", content="b"),
    ]
    store.upsert(chunks, [[0.1] * 8, [0.2] * 8])

    n = store.delete_by_doc("d1")
    assert n == 1
    assert "c1" not in fake._data
    assert "c2" in fake._data


def test_milvus_get_by_ids(monkeypatch):
    from standard_rag.stores.vector import milvus as mod
    fake = _FakeClient()
    monkeypatch.setattr(mod, "_MilvusClient", lambda **kw: fake)
    monkeypatch.setattr(mod, "_PYMILVUS_AVAILABLE", True)
    store = mod.MilvusVectorStore(uri="localhost:19530", dim=8)

    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", tenant_id="t1", content="hello",
              meta={"kb_id": "k1"}),
        Chunk(chunk_id="c2", doc_id="d1", tenant_id="t1", content="world"),
    ]
    store.upsert(chunks, [[0.1] * 8, [0.2] * 8])

    got = store.get_by_ids(["c1", "c2", "c3"])
    assert len(got) == 2
    assert {c.chunk_id for c in got} == {"c1", "c2"}


@pytest.mark.skipif(
    True,  # 默认 skip，需要真实 Milvus 服务时手动改
    reason="需要真实 Milvus 服务，手动启用",
)
def test_milvus_real_service_integration():
    """真实 Milvus 服务集成测试：手动起 Milvus 后启用。

    docker run -d --name milvus-standalone \\
      -p 19530:19530 -p 9091:9091 \\
      milvusdb/milvus:latest milvus run standalone
    """
    from standard_rag.stores.vector.milvus import MilvusVectorStore
    store = MilvusVectorStore(uri="localhost:19530", dim=8, collection_name="test_stdrag")
    c = Chunk(chunk_id="r1", doc_id="rd", tenant_id="t1", content="real test")
    store.upsert([c], [[0.1] * 8])
    r = store.search([0.1] * 8, top_k=1)
    assert len(r) == 1
    store.delete_by_doc("rd")
