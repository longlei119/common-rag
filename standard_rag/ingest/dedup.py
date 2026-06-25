"""去重：精确 hash + SimHash 近似 + chunk 级 hash。

设计文档 §4 第 122 行 + §11：
- 全文 SHA256 精确去重
- SimHash/MinHash 近似去重，保留最新+最长+最权威版本
- chunk 级 hash 去重，过滤模板段（页眉页脚/免责声明）
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


def exact_hash(text: str) -> str:
    """SHA256 全文哈希。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokenize(text: str) -> list[str]:
    """简易分词：中英混合。"""
    text = text.lower()
    tokens = [t for t in re.findall(r"[a-z0-9]+", text) if len(t) >= 2]
    tokens.extend(ch for ch in text if "一" <= ch <= "鿿")
    return tokens


def simhash(text: str, hash_bits: int = 64) -> int:
    """64-bit SimHash：基于 token hash 加权。

    相似文本的 SimHash 汉明距离小。
    """
    tokens = _tokenize(text)
    if not tokens:
        return 0
    v = [0] * hash_bits
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        for i in range(hash_bits):
            bit = (h >> i) & 1
            v[i] += 1 if bit else -1
    fingerprint = 0
    for i in range(hash_bits):
        if v[i] > 0:
            fingerprint |= (1 << i)
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """汉明距离：两个整数的二进制不同位数。"""
    return bin(a ^ b).count("1")


@dataclass
class DedupResult:
    doc_id: str
    is_duplicate: bool
    duplicate_of: str | None = None
    hash: str = ""
    simhash: int = 0


@dataclass
class Deduplicator:
    """文档级去重器：精确 + 近似。

    check_and_add 返回 DedupResult；is_duplicate=True 时未加入已知集合。
    """

    simhash_threshold: int = 3
    _exact: dict[str, str] = field(default_factory=dict)       # hash -> doc_id
    _sim: list[tuple[str, int]] = field(default_factory=list)  # (doc_id, simhash)

    def check_and_add(self, doc_id: str, text: str) -> DedupResult:
        h = exact_hash(text)
        # 精确去重
        if h in self._exact:
            return DedupResult(
                doc_id=doc_id, is_duplicate=True,
                duplicate_of=self._exact[h], hash=h,
            )
        # 近似去重
        sh = simhash(text)
        for other_id, other_sh in self._sim:
            if hamming_distance(sh, other_sh) <= self.simhash_threshold:
                return DedupResult(
                    doc_id=doc_id, is_duplicate=True,
                    duplicate_of=other_id, hash=h, simhash=sh,
                )
        # 新文档
        self._exact[h] = doc_id
        self._sim.append((doc_id, sh))
        return DedupResult(doc_id=doc_id, is_duplicate=False, hash=h, simhash=sh)

    def is_duplicate(self, text: str) -> bool:
        """仅检查不加入。"""
        h = exact_hash(text)
        if h in self._exact:
            return True
        sh = simhash(text)
        return any(hamming_distance(sh, osh) <= self.simhash_threshold for _, osh in self._sim)

    def known_docs(self) -> set[str]:
        return {doc_id for doc_id, _ in self._sim}
