"""批量评测 runner：rung × query，生成 per_query 并汇总报告。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from ..config import CHUNKS_PATH, RESULTS_DIR
from ..rag.pipeline import run_rung
from ..rag.rungs import resolve_rungs
from ..rag.services import RAGServices
from .judge import judge_answer
from .metrics import score_result, summarize
from .report import write_reports
from .schema import load_queries, validate_queries


def _empty_error_record(query: dict, rung: str, message: str) -> dict:
    """构造失败记录：retrieval/answer 指标留空，summary 会从分母剔除。"""
    return {
        "qid": query["qid"],
        "rung": rung,
        "type": query.get("type", ""),
        "theme": query.get("theme", ""),
        "question": query["question"],
        "should_abstain": query["should_abstain"],
        "answer": "",
        "abstained": False,
        "citations": [],
        "hits": [],
        "candidates": [],
        "context_tokens": 0,
        "usage": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
        "latency_ms": 0.0,
        "trajectory": [],
        "error": message,
    }


def run_eval(
    queries_path: Path,
    rungs: str | list[str] = "all",
    *,
    workers: int = 2,
    limit: int = 0,
    skip_judge: bool = False,
    out_dir: Path | None = None,
    run_name: str | None = None,
    chunks_path: Path | None = CHUNKS_PATH,
    services: RAGServices | None = None,
    judge_fn=judge_answer,
    write: bool = True,
) -> dict:
    """在 `queries_path` 上评测指定 rungs，返回 records/summary/out_dir。"""
    queries = load_queries(Path(queries_path))
    validate_queries(queries, chunks_path)
    if limit and limit > 0:
        queries = queries[:limit]
    rung_list = resolve_rungs(rungs) if isinstance(rungs, str) else list(rungs)
    services = services or RAGServices()

    def evaluate_one(rung: str, query: dict) -> dict:
        record = {
            "qid": query["qid"],
            "rung": rung,
            "type": query.get("type", ""),
            "theme": query.get("theme", ""),
            "question": query["question"],
            "should_abstain": query["should_abstain"],
        }
        try:
            result = run_rung(
                query["question"], rung, qtype=query.get("type", ""), services=services)
        except Exception as exc:  # noqa: BLE001
            return _empty_error_record(query, rung, f"{type(exc).__name__}: {exc}")

        judge_result = None
        judge_error = None
        answer = str(result.get("answer") or "").strip()
        abstained = bool(result.get("abstained")) or answer.startswith("无法回答")
        need_judge = not skip_judge and not query["should_abstain"] and not abstained and answer
        if need_judge:
            try:
                judge_result = judge_fn(query["question"], query["gold_answer"], answer)
            except Exception as exc:  # noqa: BLE001
                judge_error = f"{type(exc).__name__}: {exc}"

        metrics = score_result(query, result, judge_result, skip_judge=skip_judge)
        record.update({
            "answer": result.get("answer", ""),
            "abstained": result.get("abstained", False),
            "routed_rung": result.get("routed_rung", rung),
            "route_reason": result.get("route_reason", ""),
            "citations": result.get("citations", []),
            "hits": result.get("hits", []),
            "candidates": result.get("candidates", []),
            "context_tokens": result.get("context_tokens", 0),
            "usage": result.get("usage", {}),
            "latency_ms": result.get("latency_ms", 0.0),
            "trajectory": result.get("trajectory", []),
            **metrics,
        })
        if judge_error:
            record["judge_error"] = judge_error
            record["correct"] = None
        return record

    tasks = [(rung, query) for rung in rung_list for query in queries]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        records = list(pool.map(lambda task: evaluate_one(*task), tasks))

    summary = summarize(records)
    name = run_name or f"{Path(queries_path).stem}-{'-'.join(rung_list)}"
    if out_dir is None:
        out_dir = RESULTS_DIR / name
    meta = {
        "queries_path": str(queries_path),
        "queries": len(queries),
        "rungs": rung_list,
        "workers": workers,
        "skip_judge": skip_judge,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if write:
        write_reports(records, summary, Path(out_dir), run_name=name, meta=meta)
    return {"records": records, "summary": summary, "out_dir": str(out_dir), "meta": meta}
