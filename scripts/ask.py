"""单题问答 CLI（P1 支持 r0_dense）。

    uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r0_dense
"""

from __future__ import annotations

import argparse
import json
import sys

from ohmyrags.rag.pipeline import PipelineError, run_rung


def main() -> int:
    """解析问题与 rung，运行一次检索+生成并打印结果。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--rung", default="r0_dense")
    ap.add_argument("--json", action="store_true", help="输出完整 JSON")
    args = ap.parse_args()
    try:
        result = run_rung(args.question, args.rung)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"rung: {result['rung']}")
    print(f"answer: {result['answer']}")
    print(f"citations: {result['citations']}")
    print(f"latency_ms: {result['latency_ms']}  context_tokens: {result['context_tokens']}")
    print("hits:")
    for rank, hit in enumerate(result["hits"], start=1):
        print(f"  [{rank}] {hit['chunk_id']} {hit.get('title', '')} score={hit.get('score', 0):.4f} {hit.get('source', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
