"""ingest 扩展测试：clean + dedup + incremental。"""

from __future__ import annotations

from standard_rag.ingest.clean import (
    clean_text,
    strip_boilerplate,
    strip_repeated_headers,
)
from standard_rag.ingest.dedup import (
    DedupResult,
    Deduplicator,
    exact_hash,
    simhash,
    hamming_distance,
)
from standard_rag.ingest.incremental import IncrementalManager


# ===== clean =====
def test_clean_text_strips_control_chars():
    """过滤控制字符与零宽字符。"""
    s = "hello\x00world\x07​end"
    out = clean_text(s)
    assert "\x00" not in out
    assert "\x07" not in out
    assert "​" not in out
    assert "hello" in out and "world" in out


def test_clean_text_collapses_whitespace():
    s = "line1\n\n\n\n\nline2   spaced"
    out = clean_text(s)
    assert "\n\n\n" not in out
    assert "  " not in out


def test_strip_boilerplate_removes_nav():
    """剥离 HTML boilerplate（导航/cookie/页脚）。"""
    html = """
    <nav>首页 产品 关于 联系</nav>
    <main>正文内容 RAG 检索增强</main>
    <footer>版权所有 © 2026 | 隐私政策 | Cookie 设置</footer>
    """
    out = strip_boilerplate(html)
    assert "正文内容" in out
    assert "隐私政策" not in out
    assert "Cookie 设置" not in out


def test_strip_repeated_headers():
    """PDF 重复页眉页脚过滤：跨页重复的短行去除。"""
    text = (
        "公司年报 2024\n"
        "第一节内容这里。\n"
        "公司年报 2024\n"
        "第二节内容这里。\n"
        "公司年报 2024\n"
        "第三节内容这里。\n"
        "第 12 页 / 共 50 页\n"
    )
    out = strip_repeated_headers(text)
    # 重复出现的"公司年报 2024"应被去除
    assert out.count("公司年报 2024") == 0
    assert "第一节内容" in out


# ===== dedup =====
def test_exact_hash_same_content():
    """相同内容 hash 一致。"""
    assert exact_hash("hello") == exact_hash("hello")
    assert exact_hash("hello") != exact_hash("world")


def test_simhash_near_duplicates():
    """SimHash 汉明距离：相似文本距离小。"""
    a = "RAG 是检索增强生成技术，结合检索与生成"
    b = "RAG 是检索增强生成技术，结合检索与生成。"
    c = "完全不同的另一段内容，关于数据库"
    ha = simhash(a)
    hb = simhash(b)
    hc = simhash(c)
    assert hamming_distance(ha, hb) <= 3
    assert hamming_distance(ha, hc) > 3


def test_deduplicator_exact():
    """精确去重：同 hash 文档只保留一份。"""
    d = Deduplicator(simhash_threshold=3)
    r1 = d.check_and_add("doc_1", "相同内容")
    r2 = d.check_and_add("doc_2", "相同内容")
    assert r1.is_duplicate is False
    assert r2.is_duplicate is True
    assert r2.duplicate_of == "doc_1"


def test_deduplicator_near_duplicate():
    """近似去重：SimHash 距离小于阈值判为重复。"""
    d = Deduplicator(simhash_threshold=3)
    text_a = "RAG 是检索增强生成技术，结合检索与生成"
    text_b = "RAG 是检索增强生成技术，结合检索与生成。"
    r1 = d.check_and_add("doc_1", text_a)
    r2 = d.check_and_add("doc_2", text_b)
    assert r1.is_duplicate is False
    assert r2.is_duplicate is True


def test_deduplicator_different_not_dup():
    d = Deduplicator(simhash_threshold=3)
    d.check_and_add("doc_1", "完全不同内容一")
    r = d.check_and_add("doc_2", "完全不同的另一段内容二")
    assert r.is_duplicate is False


# ===== incremental =====
def test_incremental_manager_version():
    """kb_version 递增 + 删后重灌触发版本升版。"""
    mgr = IncrementalManager()
    assert mgr.version("kb_1") == 0
    mgr.bump("kb_1")
    assert mgr.version("kb_1") == 1
    mgr.bump("kb_1")
    assert mgr.version("kb_1") == 2


def test_incremental_manager_kb_isolation():
    """不同 kb 版本独立。"""
    mgr = IncrementalManager()
    mgr.bump("kb_1")
    mgr.bump("kb_1")
    mgr.bump("kb_2")
    assert mgr.version("kb_1") == 2
    assert mgr.version("kb_2") == 1
