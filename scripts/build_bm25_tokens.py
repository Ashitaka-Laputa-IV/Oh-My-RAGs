"""切词 data/chunks.jsonl 并缓存到 data/bm25/。

    uv run python -m scripts.build_bm25_tokens
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ohmyrags.config import BM25_DIR, CHUNKS_PATH
from ohmyrags.rag.bm25 import build_token_cache


def main() -> int:
    """切词全部 chunks 并写出 tokens.jsonl + manifest.json。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    ap.add_argument("--out-dir", type=Path, default=BM25_DIR)
    args = ap.parse_args()
    if not args.chunks.exists():
        print(f"missing {args.chunks}")
        return 2
    manifest = build_token_cache(args.chunks, args.out_dir)
    print(f"chunks={manifest['chunks']} total_tokens={manifest['total_tokens']} "
          f"elapsed={manifest['elapsed_sec']}s")
    print(f"wrote {args.out_dir / 'tokens.jsonl'} and {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
