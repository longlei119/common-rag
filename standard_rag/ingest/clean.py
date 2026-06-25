"""文本清洗：HTML boilerplate / 页眉页脚 / 乱码过滤。

设计文档 §4 第 121 行 + §11：清洗去 boilerplate / 页眉页脚 / 乱码。
对 loader 抽取后的纯文本做后处理。
"""

from __future__ import annotations

import re
import unicodedata

# 控制字符（保留 \t \n），零宽字符
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f​‌‍﻿]")
_MULTI_BLANK_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# boilerplate 关键词（导航/页脚/cookie/版权），按行匹配
_BOILERPLATE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"^\s*(首页|主页|返回首页)\s*$",
        r"^\s*(产品|关于我们|联系我们|关于|联系)\s*$",
        r"^\s*(登录|注册|登出|sign\s?in|sign\s?up|log\s?in|log\s?out)\s*$",
        r"版权所有|©|all\s+rights\s+reserved",
        r"隐私政策|privacy\s+policy|cookie\s+(设置|政策|policy)",
        r"使用条款|terms\s+of\s+(use|service)",
        r"^\s*[\d\s/]*页\s*$",            # "第 X 页" / "X / Y"
        r"^\s*[\d\s/]*共\s*\d+\s*页\s*$",
    ]
]


def clean_text(text: str) -> str:
    """去控制字符 + 折叠空白。"""
    if not text:
        return ""
    # NFC 归一化（合并组合字符）
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub("", text)
    text = _MULTI_BLANK_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def strip_boilerplate(text: str) -> str:
    """剥离 HTML boilerplate 行：导航/页脚/cookie/版权等。

    按行过滤，命中任一 boilerplate 模式的行去除。
    """
    if not text:
        return ""
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            out_lines.append("")
            continue
        if any(p.search(stripped) for p in _BOILERPLATE_PATTERNS):
            continue
        out_lines.append(line)
    return "\n".join(out_lines).strip()


def strip_repeated_headers(
    text: str,
    min_occurrences: int = 3,
    max_header_len: int = 40,
) -> str:
    """PDF 重复页眉页脚过滤：跨页重复出现的短行去除。

    出现次数 >= min_occurrences 且长度 <= max_header_len 的行视为页眉页脚。
    """
    if not text:
        return ""
    lines = text.splitlines()
    counts: dict[str, int] = {}
    for line in lines:
        s = line.strip()
        if not s or len(s) > max_header_len:
            continue
        counts[s] = counts.get(s, 0) + 1
    headers = {s for s, n in counts.items() if n >= min_occurrences}
    if not headers:
        return text
    out = [line for line in lines if line.strip() not in headers]
    return "\n".join(out).strip()
