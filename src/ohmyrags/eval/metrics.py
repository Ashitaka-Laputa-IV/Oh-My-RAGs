"""评测指标：纯函数，无 IO / 无 LLM。"""

from __future__ import annotations

import math
import re
import statistics

from ..config import PRICE_INPUT_PER_TOKEN, PRICE_OUTPUT_PER_TOKEN


def _norm(text: str) -> str:
    """去掉所有空白字符，供 evidence 子串匹配。"""
    return re.sub(r"\s+", "", str(text or ""))


def evidence_in(text: str, evidence: str) -> bool:
    """判断 evidence 是否出现在 text 中；允许用 evidence 前 12 字兜底。"""
    a = _norm(text)
    b = _norm(evidence)
    if not a or not b:
        return False
    return b in a or (len(b) >= 12 and b[:12] in a)


def _hit_doc_ids(hit: dict) -> set[str]:
    """读取 hit 的 doc_id / doc_ids。"""
    ids = hit.get("doc_ids")
    if ids:
        return set(ids)
    return {hit["doc_id"]} if hit.get("doc_id") else set()


def _relevant(hit: dict, evidence: str, gold_docs: set[str]) -> bool:
    """判断 hit 是否相关：RAPTOR 摘要按覆盖 gold 文档算命中，其余看 evidence。"""
    if str(hit.get("chunk_id", "")).startswith("raptor:"):
        return bool(gold_docs & _hit_doc_ids(hit))
    return evidence_in(hit.get("text", ""), evidence)


def retrieval_scores(query: dict, hits: list[dict]) -> dict:
    """计算 evidence 级与 doc 级检索指标；无 gold 的题返回 None。"""
    hits = hits or []
    gold_docs = set(query.get("gold_doc_ids") or [])
    evidence = str(query.get("evidence") or "")

    evidence_rank = None
    if evidence:
        evidence_rank = next(
            (rank for rank, h in enumerate(hits, start=1)
             if _relevant(h, evidence, gold_docs)),
            None,
        )
    doc_rank = None
    if gold_docs:
        doc_rank = next(
            (rank for rank, h in enumerate(hits, start=1)
             if gold_docs & _hit_doc_ids(h)),
            None,
        )

    scores: dict = {}
    for k in (1, 3, 5):
        scores[f"evidence_recall@{k}"] = (
            None if not evidence else int(evidence_rank is not None and evidence_rank <= k)
        )
        scores[f"doc_recall@{k}"] = (
            None if not gold_docs else int(doc_rank is not None and doc_rank <= k)
        )
    scores["doc@1"] = None if not gold_docs else int(doc_rank == 1)
    top5_docs: set[str] = set()
    for hit in hits[:5]:
        top5_docs |= _hit_doc_ids(hit)
    scores["doc_all@5"] = None if not gold_docs else int(gold_docs <= top5_docs)
    scores["mrr@10"] = (
        None if not evidence else
        (round(1.0 / evidence_rank, 4) if evidence_rank is not None and evidence_rank <= 10 else 0.0)
    )

    if not evidence:
        scores["ndcg@10"] = None
    else:
        rels = [1 if _relevant(h, evidence, gold_docs) else 0 for h in hits[:10]]
        dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
        ideal = sorted(rels, reverse=True)
        idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
        scores["ndcg@10"] = round(dcg / idcg, 4) if idcg else 0.0
    return scores


def cost_usd(usage: dict | None) -> float:
    """按 token 用量和配置单价估算单题成本（embedding/rerank 免费记 0）。"""
    usage = usage or {}
    return round(
        int(usage.get("tokens_in", 0) or 0) * PRICE_INPUT_PER_TOKEN
        + int(usage.get("tokens_out", 0) or 0) * PRICE_OUTPUT_PER_TOKEN,
        8,
    )


def score_result(
    query: dict,
    result: dict,
    judge_result: dict | None = None,
    *,
    skip_judge: bool = False,
) -> dict:
    """合并检索指标、答案正确/弃答判定与成本。"""
    hits = result.get("hits") or []
    scores = retrieval_scores(query, hits)
    answer = str(result.get("answer") or "").strip()
    abstained = bool(result.get("abstained")) or answer.startswith("无法回答")
    if query["should_abstain"]:
        correct = None
        abstain_correct = int(abstained)
        judge_reason = ""
    else:
        abstain_correct = None
        judge_reason = (judge_result or {}).get("reason", "")
        if skip_judge:
            correct = None
        elif abstained or not answer:
            correct = 0
        else:
            correct = int(bool((judge_result or {}).get("correct")))
    scores.update({
        "abstained": abstained,
        "correct": correct,
        "abstain_correct": abstain_correct,
        "judge_reason": judge_reason,
        "cost_usd": cost_usd(result.get("usage")),
    })
    return scores


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson 95% 置信区间；n<=0 返回 None。"""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _mean(values: list[float | int | None]) -> float | None:
    """过滤 None 后求平均；空列表返回 None。"""
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _percentile(values: list[float], p: float) -> float | None:
    """最近秩法百分位；空列表返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
    return round(float(ordered[idx]), 1)


def summarize(records: list[dict]) -> dict:
    """按 rung 汇总指标、Wilson CI、成本延迟和 composite。"""
    rungs: list[str] = []
    for r in records:
        if r["rung"] not in rungs:
            rungs.append(r["rung"])
    summary: dict = {}
    for rung in rungs:
        items = [r for r in records if r["rung"] == rung]
        valid = [r for r in items if not r.get("error")]
        err = len(items) - len(valid)

        answer_items = [r for r in valid if r.get("correct") is not None]
        acc = _mean([r["correct"] for r in answer_items])
        acc_ci = wilson_ci(sum(r["correct"] for r in answer_items), len(answer_items))
        abstain_items = [r for r in valid if r.get("abstain_correct") is not None]
        abstain_acc = _mean([r["abstain_correct"] for r in abstain_items])
        abstain_ci = wilson_ci(sum(r["abstain_correct"] for r in abstain_items), len(abstain_items))

        entry: dict = {"n": len(items), "err": err}
        entry.update({
            "accuracy": acc,
            "accuracy_ci": list(acc_ci) if acc_ci else None,
            "abstain_accuracy": abstain_acc,
            "abstain_accuracy_ci": list(abstain_ci) if abstain_ci else None,
        })
        for key in (
            "evidence_recall@1", "evidence_recall@3", "evidence_recall@5",
            "doc@1", "doc_recall@3", "doc_recall@5", "doc_all@5",
            "mrr@10", "ndcg@10",
        ):
            entry[key] = _mean([r.get(key) for r in valid])
        ev1_items = [r for r in valid if r.get("evidence_recall@1") is not None]
        ev1_ci = wilson_ci(sum(r["evidence_recall@1"] for r in ev1_items), len(ev1_items))
        entry["evidence_recall@1_ci"] = list(ev1_ci) if ev1_ci else None
        entry["usd_per_query"] = _mean([r.get("cost_usd") for r in valid])
        entry["usd_cold_per_query"] = entry["usd_per_query"]
        latencies = [float(r.get("latency_ms", 0.0)) for r in valid]
        entry["p50_ms"] = _percentile(latencies, 0.50)
        entry["p95_ms"] = _percentile(latencies, 0.95)

        if None not in (acc, entry["evidence_recall@1"], entry["mrr@10"], entry["usd_cold_per_query"]):
            quality = 0.50 * acc + 0.30 * entry["evidence_recall@1"] + 0.20 * entry["mrr@10"]
            entry["composite"] = round(
                100 * quality / (1 + 100 * entry["usd_cold_per_query"]), 1)
        else:
            entry["composite"] = None
        summary[rung] = entry
    return summary
