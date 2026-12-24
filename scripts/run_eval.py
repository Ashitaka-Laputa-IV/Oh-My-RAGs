"""批量评测 CLI：跑 rung × query，输出 leaderboard。

    uv run python -m scripts.run_eval --queries eval/queries/auto50.jsonl --rungs r0_dense
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ohmyrags.eval.runner import run_eval


def main() -> int:
    """解析参数、运行评测并打印结果目录与摘要。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=Path("eval/queries/auto50.jsonl"))
    ap.add_argument("--rungs", default="all", help="all 或逗号分隔的 rung 名")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    try:
        result = run_eval(
            args.queries,
            args.rungs,
            workers=args.workers,
            limit=args.limit,
            skip_judge=args.skip_judge,
            out_dir=args.out,
            run_name=args.run_name,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {result['out_dir']}")
    for rung, s in result["summary"].items():
        print(f"{rung}: n={s['n']} err={s['err']} acc={s['accuracy']} "
              f"evidence@1={s['evidence_recall@1']} composite={s['composite']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
