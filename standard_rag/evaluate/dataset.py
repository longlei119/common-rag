"""golden dataset 加载与样本数据类型。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GoldenSample:
    query_id: str
    query: str
    positive_doc_ids: list[str]
    answer_ref: str | None = None
    tags: list[str] = field(default_factory=list)
    language: str = "zh"
    difficulty: str = "medium"


def load_golden_dataset(data: list[dict[str, Any]]) -> list[GoldenSample]:
    """从 list[dict] 构造 GoldenSample 列表，校验必填字段。"""
    samples: list[GoldenSample] = []
    for i, item in enumerate(data):
        if "query" not in item or "positive_doc_ids" not in item:
            raise ValueError(f"样本 #{i} 缺少必填字段 query 或 positive_doc_ids")
        samples.append(GoldenSample(
            query_id=item.get("query_id", f"q_{i:04d}"),
            query=item["query"],
            positive_doc_ids=list(item["positive_doc_ids"]),
            answer_ref=item.get("answer_ref"),
            tags=list(item.get("tags", [])),
            language=item.get("language", "zh"),
            difficulty=item.get("difficulty", "medium"),
        ))
    return samples


def load_golden_jsonl(path: str) -> list[GoldenSample]:
    """从 JSONL 文件加载。"""
    data: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return load_golden_dataset(data)
