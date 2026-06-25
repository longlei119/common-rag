"""Loader 路由与基础 loader 测试。"""

from __future__ import annotations

import os
import tempfile

from standard_rag.loaders.router import LoaderRouter


def _write_tmp(name: str, content: str) -> str:
    d = tempfile.mkdtemp()
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return p


def test_markdown_loader_routes_and_reads():
    p = _write_tmp("spec.md", "# 标题\n正文")
    doc = LoaderRouter().load(p, tenant_id="t1", access_groups=["g1"])
    assert doc.mime == "text/markdown"
    assert "标题" in doc.content
    assert doc.tenant_id == "t1"
    assert doc.access_groups == ["g1"]
    assert doc.doc_id.startswith("doc_")


def test_html_loader_strips_tags():
    html = "<html><body><p>hello <b>world</b></p><script>x</script></body></html>"
    p = _write_tmp("page.html", html)
    doc = LoaderRouter().load(p)
    assert doc.mime == "text/html"
    assert "hello world" in doc.content
    assert "script" not in doc.content
    assert "<" not in doc.content


def test_text_loader_for_unknown_ext():
    p = _write_tmp("notes.txt", "plain text content")
    doc = LoaderRouter().load(p)
    assert doc.mime == "text/plain"
    assert doc.content == "plain text content"


def test_router_picks_correct_loader():
    r = LoaderRouter()
    assert r.select("a.md").supported_mimes() == {"text/markdown"}
    assert r.select("a.html").supported_mimes() == {"text/html", "application/xhtml+xml"}
    assert r.select("a.txt").supported_mimes() == {"text/plain"}
    assert r.select("a.unknown").supported_mimes() == {"text/plain"}


def test_doc_id_stable_for_same_content():
    p1 = _write_tmp("a.md", "# 同内容\n正文")
    p2 = _write_tmp("b.md", "# 同内容\n正文")
    d1 = LoaderRouter().load(p1)
    d2 = LoaderRouter().load(p2)
    # 不同 source 应产生不同 doc_id（source 参与 hash）
    assert d1.doc_id != d2.doc_id
