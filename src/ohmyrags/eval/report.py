"""评测结果报告：per_query.jsonl + summary.json + leaderboard.md。"""

from __future__ import annotations

import json
from pathlib import Path


def _pct(value) -> str:
    """把 0–1 比例格式化成百分数；None 显示 N/A。"""
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _num(value, digits: int = 4) -> str:
    """格式化数值；None 显示 N/A。"""
    return "N/A" if value is None else f"{value:.{digits}f}"


def _ci(ci) -> str:
    """格式化 Wilson CI 区间。"""
    if not ci:
        return ""
    lo, hi = ci
    return f" [{lo * 100:.0f}–{hi * 100:.0f}]"


def render_leaderboard(summary: dict, *, run_name: str = "", meta: dict | None = None) -> str:
    """生成中文 Markdown 排行榜。"""
    meta = meta or {}
    lines = [f"# {run_name or 'eval'} · leaderboard", ""]
    if meta:
        lines.append(
            f"queries: `{meta.get('queries_path', '')}`  n={meta.get('queries', '')}  "
            f"workers={meta.get('workers', '')}  skip_judge={meta.get('skip_judge', False)}"
        )
        lines.append("")
    lines.extend([
        "| rung | 综合 | err | 可答 acc (95% CI) | 弃答 acc | evidence R@1 | R@3 | R@5 | doc@5 | doc all@5 | MRR@10 | cold $/q | p50 | p95 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rung, s in summary.items():
        lines.append(
            f"| `{rung}` | {_num(s.get('composite'), 1)} | {s.get('err', 0)} | "
            f"{_pct(s.get('accuracy'))}{_ci(s.get('accuracy_ci'))} | "
            f"{_pct(s.get('abstain_accuracy'))}{_ci(s.get('abstain_accuracy_ci'))} | "
            f"{_pct(s.get('evidence_recall@1'))}{_ci(s.get('evidence_recall@1_ci'))} | "
            f"{_pct(s.get('evidence_recall@3'))} | {_pct(s.get('evidence_recall@5'))} | "
            f"{_pct(s.get('doc_recall@5'))} | {_pct(s.get('doc_all@5'))} | "
            f"{_num(s.get('mrr@10'))} | ${_num(s.get('usd_cold_per_query'), 5)} | "
            f"{_num(s.get('p50_ms'), 0)}ms | {_num(s.get('p95_ms'), 0)}ms |"
        )
    lines.extend([
        "",
        "说明：",
        "- 可答 acc 只算可回答题；弃答 acc 只算 should_abstain 题；错误题从分母剔除。",
        "- evidence R@k = gold evidence 是否进入最终 top-k 上下文；doc all@5 要求所有 gold 文档都进 top-5。",
        "- 综合分 = 100 × (0.50×可答 acc + 0.30×evidence R@1 + 0.20×MRR@10) / (1 + 100×cold $/q)。",
        "- 方括号为 Wilson 95% 置信区间；p50/p95 为单题端到端延迟。",
    ])
    return "\n".join(lines) + "\n"


def write_reports(
    records: list[dict],
    summary: dict,
    out_dir: Path,
    *,
    run_name: str = "",
    meta: dict | None = None,
) -> None:
    """把 per_query / summary / leaderboard 写到 out_dir。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    payload = {
        "run_name": run_name,
        "meta": meta or {},
        "rungs": summary,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "leaderboard.md").write_text(
        render_leaderboard(summary, run_name=run_name, meta=meta), encoding="utf-8")
