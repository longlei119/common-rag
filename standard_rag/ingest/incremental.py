"""增量更新管理：kb_version 驱动缓存失效。

设计文档 §4 第 123 行 + §11：
- 文档变更：delete(doc_id) → 重新 ingest → kb_version++
- 知识库版本升版 → 清语义缓存
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class IncrementalManager:
    """知识库版本管理。

    kb_version 升版时机：文档增删改后调用 bump(kb_id)。
    缓存层（semantic_cache）监听 version 变化以失效同 kb 的缓存。
    """

    _versions: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def version(self, kb_id: str) -> int:
        """查询 kb 当前版本，未初始化返回 0。"""
        return self._versions.get(kb_id, 0)

    def bump(self, kb_id: str) -> int:
        """kb_version++ 并返回新版本号。"""
        with self._lock:
            v = self._versions.get(kb_id, 0) + 1
            self._versions[kb_id] = v
            return v

    def reset(self, kb_id: str) -> None:
        """重置 kb 版本（删除整个知识库时用）。"""
        with self._lock:
            self._versions.pop(kb_id, None)

    def all_versions(self) -> dict[str, int]:
        """快照：所有 kb 的当前版本。"""
        return dict(self._versions)
