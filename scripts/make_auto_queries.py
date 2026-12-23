"""自动从文档中段 chunk 生成 50 道简易评测题。

    uv run python -m scripts.make_auto_queries            # 五主题各 10 题
    uv run python -m scripts.make_auto_queries --dry-run  # 只看候选
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel

from ohmyrags.config import CHUNKS_PATH, CORPUS_PATH
from ohmyrags.corpus.themes import THEMES

PROMPT = """你是中文维基百科的出题人。根据下面的条目片段，写一道中文事实题。
要求：
1. 只问片段中明确写出的一个事实，答案唯一。
2. 题面自包含、语法自然、不超过 60 字；直接写条目主体或实体名，不用“该/本/其/他/这/那/双方/二人/上述/片段中/根据片段”等指代。
3. 答案不超过 20 字，优先名词、数字、日期或职务；不要整句，也不要重复题干已出现的词（如问“哪一集团的总裁”只答集团名）。
4. 答案必须逐字出现在 evidence 中；evidence 是片段中连续原文 10-40 字。
5. 只输出 JSON。
文档标题：{title}
片段：
{chunk}
"""

REVIEW_PROMPT = """你是 RAG 评测题库审校。判断下面这道中文事实题是否合格：
1. 题面自包含、语法自然、不超过 60 字，不依赖前文，不出现“该/本/其/他/这/那/双方/二人/上述/片段中”等指代。
2. 只问一个明确事实，答案唯一；答案不超过 20 字，不是整句，不重复题干已有短语。
3. 答案逐字出现在 evidence 中；evidence 是片段连续原文且足以单独支撑答案；答案与片段事实一致。
题目：{question}
答案：{answer}
evidence：{evidence}
片段：
{chunk}
只输出 JSON。
"""


class QuestionDraft(BaseModel):
    """LLM 返回的单道候选题结构。"""

    question: str
    answer: str
    evidence: str


class Review(BaseModel):
    """审校结果。"""

    ok: bool
    issues: list[str]


def pick_candidates(docs: list[dict], chunks: list[dict], n: int, seed: int) -> list[dict]:
    """每个主题挑 n 个候选：不同文档、中段、>=250 字、优先含数字。"""
    rng = random.Random(seed)
    by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)

    picked: list[dict] = []
    for theme in THEMES:
        pool = [d for d in docs if d["theme"] == theme]
        rng.shuffle(pool)
        count = 0
        for doc in pool:
            chunks_doc = sorted(by_doc.get(doc["doc_id"], []), key=lambda c: c["seq"])
            if len(chunks_doc) < 2:
                continue
            inner = [c for c in chunks_doc[1:-1] if len(c["text"]) >= 250]
            if not inner:
                continue
            middle = inner[: max(1, (len(chunks_doc) - 1) // 2)]
            digits = [c for c in middle if re.search(r"\d", c["text"])]
            picked.append({"theme": theme, "doc": doc, "chunk": rng.choice(digits or middle)})
            count += 1
            if count >= n:
                break
    return picked


def make_one(question_maker, reviewer, item: dict) -> dict | None:
    """对单个 chunk 出题、硬校验并请审校复核；不合格带反馈重试，最多 2 次。"""
    doc, chunk = item["doc"], item["chunk"]
    body = chunk["text"][:1800]
    feedback = ""
    for _ in range(2):
        try:
            draft = question_maker.invoke(PROMPT.format(title=doc["title"], chunk=body) + feedback)
        except Exception:  # noqa: BLE001
            continue
        q, a, e = draft.question.strip(), draft.answer.strip(), draft.evidence.strip()
        if not (
            q and a and e
            and 8 <= len(q) <= 60 and 0 < len(a) <= 20 and 10 <= len(e) <= 40
            and a in e and e in body and a not in q
            and not re.search(r"片段|本文|文中|上述|双方|二人", q)
        ):
            feedback = "\n\n上一次输出不合格：检查字数上限、答案必须逐字出现在 evidence 中、题面不得依赖前文。请重写。"
            continue
        try:
            review = reviewer.invoke(REVIEW_PROMPT.format(
                question=q, answer=a, evidence=e, chunk=body))
        except Exception:  # noqa: BLE001
            continue
        if not review.ok:
            feedback = "\n\n上一次不合格：" + "；".join(review.issues[:3]) + "。请重写。"
            continue
        return {
            "type": "auto",
            "theme": item["theme"],
            "question": q,
            "gold_answer": a,
            "gold_doc_ids": [doc["doc_id"]],
            "gold_chunk_ids": [chunk["chunk_id"]],
            "evidence": e,
            "should_abstain": False,
            "authored": "llm",
        }
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    ap.add_argument("--out", type=Path, default=Path("eval/queries/auto50.jsonl"))
    ap.add_argument("--per-theme", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="opencode_go/deepseek-v4.1-flash")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    started = time.perf_counter()

    docs = [json.loads(l) for l in args.corpus.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    chunks = [json.loads(l) for l in args.chunks.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    candidates = pick_candidates(docs, chunks, args.per_theme + 5, args.seed)
    print(f"candidates: {len(candidates)}")
    if args.dry_run:
        return 0

    # OpenCode Go 网关要求 x-opencode-session 路由头；其余 base_url/key 由 provider 自动处理。
    session = os.environ.get("OPENCODE_SESSION_ID") or f"ses_{uuid.uuid4().hex}"
    llm = ChatLiteLLM(
        model=args.model, temperature=0, max_tokens=2000,
        extra_headers={"x-opencode-session": session},
    )
    question_maker = llm.with_structured_output(QuestionDraft)
    reviewer = llm.with_structured_output(Review)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda item: make_one(question_maker, reviewer, item), candidates))

    kept: dict[str, list[dict]] = {t: [] for t in THEMES}
    for item, row in zip(candidates, results):
        bucket = kept[item["theme"]]
        if row and len(bucket) < args.per_theme and row["question"] not in {r["question"] for r in bucket} and row["gold_answer"] not in {r["gold_answer"] for r in bucket}:
            bucket.append(row)
    rows = [row for theme in THEMES for row in kept[theme][: args.per_theme]]
    for i, row in enumerate(rows, start=1):
        row["qid"] = f"a{i:03d}"
    rows = [{"qid": row.pop("qid"), **row} for row in rows]
    print(f"valid={len(rows)} per_theme={ {t: len(kept[t][: args.per_theme]) for t in THEMES} }")
    if len(rows) < len(THEMES) * args.per_theme:
        print("aborted: not enough valid questions", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.corpus.open("rb") as handle:
        corpus_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = {
        "corpus_sha256": corpus_sha,
        "seed": args.seed,
        "model": args.model,
        "questions": len(rows),
        "themes": {t: len(kept[t][: args.per_theme]) for t in THEMES},
        "failed_candidates": sum(1 for r in results if r is None),
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.out.with_name(args.out.stem + ".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
