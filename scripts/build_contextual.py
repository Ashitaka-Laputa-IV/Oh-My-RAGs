"""生成 Contextual Retrieval 定位前缀，并可选构建独立 BM25 与 Chroma 索引。

    uv run python -m scripts.build_contextual --index
    uv run python -m scripts.build_contextual --limit 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ohmyrags.config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    CONTEXTUAL_BM25_DIR,
    CONTEXTUAL_COLLECTION,
    CONTEXTUAL_MANIFEST_PATH,
    CONTEXTUAL_PATH,
    CONTEXTUAL_WORKERS,
    CORPUS_PATH,
    DENSE_BATCH_SIZE,
)
from ohmyrags.rag.contextual import build_contextual_index, generate_contextual
from ohmyrags.rag.dense import read_jsonl


def main() -> int:
    """CLI 入口：并发补齐定位前缀，可选构建上下文索引。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    ap.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    ap.add_argument("--out", type=Path, default=CONTEXTUAL_PATH)
    ap.add_argument("--workers", type=int, default=CONTEXTUAL_WORKERS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--index", action="store_true", help="同时构建 contextual BM25 与 dense 索引")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--bm25-dir", type=Path, default=CONTEXTUAL_BM25_DIR)
    ap.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    ap.add_argument("--manifest", type=Path, default=CONTEXTUAL_MANIFEST_PATH)
    ap.add_argument("--collection", default=CONTEXTUAL_COLLECTION)
    ap.add_argument("--batch", type=int, default=DENSE_BATCH_SIZE)
    args = ap.parse_args()

    if not args.chunks.exists() or not args.corpus.exists():
        print(f"missing chunks or corpus: {args.chunks}, {args.corpus}", file=sys.stderr)
        return 2
    try:
        chunks = read_jsonl(args.chunks)
        docs = {row["doc_id"]: row["text"] for row in read_jsonl(args.corpus)}
        result = generate_contextual(
            chunks,
            docs,
            args.out,
            workers=args.workers,
            limit=args.limit,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"chunks={result['selected']} cached={result['cached']} written={result['written']} "
          f"failed={result['failed']} rows={result['rows']}")
    for error in result["errors"][:5]:
        print(f"  {error}", file=sys.stderr)

    if args.index:
        try:
            built = build_contextual_index(
                args.out,
                bm25_dir=args.bm25_dir,
                chroma_dir=args.chroma_dir,
                manifest_path=args.manifest,
                collection=args.collection,
                batch_size=args.batch,
                rebuild=args.rebuild,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED to build index: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        dense = built["dense"]
        if dense.get("status") == "up_to_date":
            print(f"contextual index up to date: chunks={dense['chunks']} collection={dense['collection']}")
        else:
            print(f"contextual index built: chunks={dense['chunks']} collection={dense['collection']} "
                  f"elapsed={dense['elapsed_sec']}s")
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
