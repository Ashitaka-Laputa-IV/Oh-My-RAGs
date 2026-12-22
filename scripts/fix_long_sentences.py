"""拆分超长句，让 chonkie 能遵守 512-token 上限。

在中文标点处拆开超过块预算的句子，再重新切块；标点保留，偏移量仍有效。

    uv run python -m scripts.fix_long_sentences
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tiktoken

from ohmyrags.config import CORPUS_PATH, ENCODING
from ohmyrags.corpus.sentences import fix


def main() -> int:
    """原地重写 `--corpus`，拆开超过 `--limit` token 的句子。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()
    enc = tiktoken.get_encoding(ENCODING)
    docs = [json.loads(line) for line in args.corpus.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    total = 0
    # 只有被改动的文档才刷新 `chars` 字段，其余原样保留。
    for doc in docs:
        fixed, changed = fix(doc["text"], enc, args.limit)
        if changed:
            doc["text"] = fixed
            doc["chars"] = len(fixed)
            total += changed
    with args.corpus.open("w", encoding="utf-8", newline="\n") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"docs={len(docs)} long sentences split={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
