"""从中文维基快照构建实验语料。

    uv run python -m scripts.prepare_corpus --size 1000                  # LLM 分类
    uv run python -m scripts.prepare_corpus --size 1000 --classifier rule # 离线规则兜底
    uv run python -m scripts.prepare_corpus --size 1000 --dry-run

流程：读 parquet/JSON -> 归一化 -> 过滤 -> 转简体 -> 五主题分类 ->
嵌套抽样 -> data/corpus.jsonl + manifest。

抽样是确定性的：rank = blake2b(seed:title)，主题交错排列，所以
--size 100 永远是 --size 2000 的前缀；doc_id 由标题派生，重新抽样后标注仍有效。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import zhconv

from ohmyrags.config import (
    CORPUS_MANIFEST_PATH,
    CORPUS_PATH,
    MAX_CHARS,
    MIN_CHARS,
    RAW_PATH,
    SAMPLE_SIZE,
    SEED,
)
from ohmyrags.corpus.cleaning import (
    EMPTY_PARENS,
    EXCLUDE_TITLE,
    clean_text,
    normalize_text,
    normalize_title,
    reject_reason,
)
from ohmyrags.corpus.themes import THEMES, build_llm, classify_rule, load_api_key


def iter_rows(path: Path):
    """从 parquet 分片或 JSON 流逐条产出 (title, text, url)。

    parquet 按 2,000 行一批读取，避免一次性加载整个分片。
    """
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        cols = [c for c in ("id", "url", "title", "text") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=2000, columns=cols):
            for row in batch.to_pylist():
                yield row.get("title", ""), row.get("text", ""), row.get("url", "")
    else:
        import ijson

        with path.open("rb") as f:
            for row in ijson.items(f, "item"):
                yield (row.get("title") or "", row.get("completion") or row.get("text") or "",
                       row.get("source") or "")


def pick_source(explicit: Path | None) -> Path:
    """优先用 `--source`，否则取 data/raw/ 下第一个大于 1MB 的 parquet/JSON。"""
    if explicit:
        return explicit
    for pattern in ("*.parquet", "*.json"):
        found = [p for p in sorted(RAW_PATH.parent.glob(pattern)) if p.stat().st_size > 1_000_000]
        if found:
            return found[0]
    return RAW_PATH


def digest(*parts: str, size: int = 8) -> str:
    """把各段用冒号拼接后算稳定的 blake2b 十六进制摘要，用于 doc_id 和排序。"""
    return hashlib.blake2b(":".join(parts).encode("utf-8"), digest_size=size).hexdigest()


def main() -> int:
    """执行完整语料流水线：扫描 -> 过滤 -> 分类 -> 抽样 -> 写出文件。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SAMPLE_SIZE)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path, default=CORPUS_PATH)
    ap.add_argument("--min-chars", type=int, default=MIN_CHARS)
    ap.add_argument("--max-chars", type=int, default=MAX_CHARS)
    ap.add_argument("--per-theme-pool", type=int, default=0, help="default: size/5*3")
    ap.add_argument("--candidate-limit", type=int, default=0, help="default: pool*6")
    ap.add_argument("--classifier", choices=["llm", "rule"], default="llm")
    ap.add_argument("--workers", type=int, default=8, help="LLM concurrency")
    ap.add_argument("--llm-model", default="deepseek-v4.1-flash")
    ap.add_argument("--llm-base", default="https://opencode.ai/inference/go/openai/v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH)
    args = ap.parse_args()
    started = time.perf_counter()

    source = pick_source(args.source)
    if not source.exists():
        print(f"source not found: {source}")
        return 2

    per_theme = max(1, args.size // len(THEMES))
    pool_size = args.per_theme_pool or per_theme * 3
    candidate_limit = args.candidate_limit or pool_size * 6

    classify = classify_rule
    classify_many = None
    usage: dict = {"calls": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}
    if args.classifier == "llm":
        key = load_api_key()
        if not key:
            print("missing OPENCODE_GO_API_KEY / OPENCODE_API_KEY / SILICONFLOW_API_KEY")
            return 2
        classify, classify_many, usage = build_llm(args.llm_model, args.llm_base, key, args.workers)
        print(f"classifier: llm ({args.llm_model}, workers={args.workers})")
    else:
        print("classifier: rule")

    seen: set[str] = set()
    candidates: list[dict] = []
    rejects: Counter = Counter()
    scanned = 0

    # 第一遍：先用便宜的规则过滤原文，直到攒够候选文档。
    for raw_title, raw_text, url in iter_rows(source):
        scanned += 1
        title = normalize_text(raw_title).replace("\n", " ")
        text = normalize_text(raw_text)
        reason = reject_reason(title, text, args.min_chars, args.max_chars)
        if reason:
            rejects[reason] += 1
            continue
        # 先转简体再做清洗，保证正则只面对一种字形。
        title = EMPTY_PARENS.sub("", zhconv.convert(title, "zh-cn")).strip()
        text = clean_text(zhconv.convert(text, "zh-cn"))
        if len(text) < args.min_chars:
            rejects["too_short_after_clean"] += 1
            continue
        if any(word in title for word in EXCLUDE_TITLE):
            rejects["title_blacklist"] += 1
            continue
        key = normalize_title(title)
        if not key or key in seen:
            rejects["duplicate"] += 1
            continue
        seen.add(key)
        candidates.append({"title": title, "text": text, "chars": len(text), "url": url or ""})
        if len(candidates) >= candidate_limit:
            break

    print(f"scanned {scanned:,} rows -> {len(candidates)} candidates")
    if args.classifier == "llm":
        print(f"classifying {len(candidates)} candidates...", file=sys.stderr)

    # 第二遍：分类候选，每个主题最多留 pool_size 篇，再按 seed 派生的哈希
    # 在主题内排序，最后交错主题实现嵌套抽样。
    picked: dict[str, list[dict]] = defaultdict(list)
    themes = (classify_many(candidates) if classify_many
              else [classify(c["title"], c["text"]) for c in candidates])
    for cand, theme in zip(candidates, themes):
        if theme is None or len(picked[theme]) >= pool_size:
            if theme is None:
                rejects["no_theme"] += 1
            continue
        picked[theme].append(
            {
                "doc_id": f"{theme}-{digest(args.seed, normalize_title(cand['title']))}",
                "title": cand["title"],
                "theme": theme,
                "text": cand["text"],
                "chars": cand["chars"],
                "url": cand["url"],
                "license": "CC-BY-SA-4.0",
                "rank": digest(args.seed, "rank", normalize_title(cand["title"]), size=16),
            }
        )

    for theme in picked:
        picked[theme].sort(key=lambda row: row["rank"])
    # 每轮每个主题取一篇交错排列，任意前缀都保持主题均衡。
    ordered: list[dict] = []
    for i in range(pool_size):
        for theme in THEMES:
            if i < len(picked.get(theme, [])):
                ordered.append(picked[theme][i])

    docs = ordered[: args.size]
    for doc in docs:
        doc.pop("rank", None)

    stats: dict[str, int] = defaultdict(int)
    for doc in docs:
        stats[doc["theme"]] += 1
    chars = sorted(doc["chars"] for doc in docs)

    print(f"\nselected {len(docs)} docs  " + "  ".join(f"{k}:{v}" for k, v in stats.items()))
    if rejects:
        print("rejected: " + "  ".join(f"{k}:{v}" for k, v in rejects.most_common()))
    if chars:
        print(f"chars min/median/max = {chars[0]} / {chars[len(chars) // 2]} / {chars[-1]}")
    elapsed = time.perf_counter() - started
    cost = usage["prompt_tokens"] / 1e6 * 0.15 + usage["completion_tokens"] / 1e6 * 0.60
    print(f"elapsed {elapsed:.1f}s  llm_calls {usage['calls']}  "
          f"tokens {usage['prompt_tokens']:,}+{usage['completion_tokens']:,}  "
          f"cost ${cost:.3f}")

    if args.dry_run:
        print("dry run: nothing written")
        return 0

    # 同时写出语料行和统计 manifest。
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(
            {
                "source": str(source),
                "dataset": "wikimedia/wikipedia" if source.suffix == ".parquet" else "third-party JSON",
                "seed": args.seed,
                "size": len(docs),
                "themes": dict(stats),
                "filters": {"min_chars": args.min_chars, "max_chars": args.max_chars,
                            "exclude_title": EXCLUDE_TITLE},
                "normalization": "zhconv zh-cn",
                "classifier": args.classifier,
                "llm_model": args.llm_model if args.classifier == "llm" else None,
                "scanned_rows": scanned,
                "rejected": dict(rejects),
                "elapsed_sec": round(elapsed, 1),
                "llm_usage": usage,
                "cost_usd": round(cost, 4),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {args.out} and {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
