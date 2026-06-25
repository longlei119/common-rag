"""命令行入口。

用法：
  python -m standard_rag eval --benchmark mini
  python -m standard_rag eval --golden golden.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

from standard_rag import RAGClient
from standard_rag.config import Settings
from standard_rag.evaluate.benchmarks.mini import MiniBenchmark
from standard_rag.evaluate.dataset import GoldenSample, load_golden_jsonl
from standard_rag.evaluate.runner import EvalRunner


def cmd_eval(args: argparse.Namespace) -> int:
    client = RAGClient.from_config_file(args.config) if args.config else RAGClient()

    if args.benchmark == "mini":
        bm = MiniBenchmark()
        corpus, queries, qrels = bm.load()
        # 灌库
        from standard_rag.core.types import Document
        for doc_id, text in corpus.items():
            client.ingest_pipeline.ingest_document(Document(
                doc_id=doc_id, source=f"mini://{doc_id}", mime="text/plain",
                content=text, tenant_id="eval",
            ))
        samples = [
            GoldenSample(query_id=qid, query=q, positive_doc_ids=qrels[qid])
            for qid, q in queries.items()
        ]
    elif args.golden:
        samples = load_golden_jsonl(args.golden)
    else:
        print("请指定 --benchmark 或 --golden", file=sys.stderr)
        return 2

    runner = EvalRunner(
        retriever=client.retriever, samples=samples,
        top_k=args.top_k, tenant_id="eval",
    )
    report = runner.run()
    print(report.to_markdown())
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"\nJSON 报告已写入 {args.json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="standard-rag", description="standard-rag CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="跑评估")
    p_eval.add_argument("--benchmark", default="mini", help="benchmark 名称（默认 mini）")
    p_eval.add_argument("--golden", help="golden dataset JSONL 路径")
    p_eval.add_argument("--config", help="配置文件路径")
    p_eval.add_argument("--top-k", type=int, default=10)
    p_eval.add_argument("--json", help="JSON 报告输出路径")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
