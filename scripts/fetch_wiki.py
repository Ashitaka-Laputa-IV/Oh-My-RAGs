"""Download the Chinese Wikipedia parquet shard into data/raw/.

    uv run python -m scripts.fetch_wiki
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from ohmyrags.config import RAW_PATH

URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
    "20231101.zh/train-00002-of-00006.parquet"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", type=Path, default=RAW_PATH)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and not args.force and args.out.stat().st_size > 0:
        print(f"exists {args.out} ({args.out.stat().st_size:,} bytes)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    request = urllib.request.Request(args.url, headers={"User-Agent": "oh-my-rags/0.1"})
    with urllib.request.urlopen(request) as response, tmp.open("wb") as handle:
        while block := response.read(1 << 20):
            handle.write(block)
    tmp.replace(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
