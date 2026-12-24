"""构建 RAPTOR 摘要树并写入独立 Chroma collection。

    uv run python -m scripts.build_raptor
    uv run python -m scripts.build_raptor --limit 20 --per-cluster 5 --levels 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ohmyrags.config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    DENSE_BATCH_SIZE,
    RAPTOR_COLLECTION,
    RAPTOR_LEVELS,
    RAPTOR_MANIFEST_PATH,
    RAPTOR_PATH,
    RAPTOR_PER_CLUSTER,
    RAPTOR_WORKERS,
)
from ohmyrags.rag.dense import read_jsonl
from ohmyrags.rag.embeddings import build_embeddings
from ohmyrags.rag.raptor import build_raptor_index, build_raptor_tree, write_raptor_nodes


def main() -> int:
    """CLI 入口：聚类摘要建树并可选写入 Chroma 摘要索引。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    ap.add_argument("--out", type=Path, default=RAPTOR_PATH)
    ap.add_argument("--per-cluster", type=int, default=RAPTOR_PER_CLUSTER)
    ap.add_argument("--levels", type=int, default=RAPTOR_LEVELS)
    ap.add_argument("--workers", type=int, default=RAPTOR_WORKERS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-index", action="store_true", help="只写 raptor.jsonl，不建 Chroma 索引")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    ap.add_argument("--manifest", type=Path, default=RAPTOR_MANIFEST_PATH)
    ap.add_argument("--collection", default=RAPTOR_COLLECTION)
    ap.add_argument("--batch", type=int, default=DENSE_BATCH_SIZE)
    args = ap.parse_args()

    if not args.chunks.exists():
        print(f"missing chunks: {args.chunks}", file=sys.stderr)
        return 2
    try:
        chunks = read_jsonl(args.chunks)
        if args.limit and args.limit > 0:
            chunks = chunks[:args.limit]
        embeddings = build_embeddings()
        existing = read_jsonl(args.out) if args.out.exists() else None
        nodes = build_raptor_tree(
            chunks,
            embeddings,
            levels=args.levels,
            per_cluster=args.per_cluster,
            workers=args.workers,
            existing_rows=existing,
        )
        write_raptor_nodes(args.out, nodes)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"leaves={len(chunks)} summary_nodes={len(nodes)} wrote {args.out}")
    if args.no_index:
        return 0
    try:
        result = build_raptor_index(
            args.out,
            chroma_dir=args.chroma_dir,
            manifest_path=args.manifest,
            collection=args.collection,
            embeddings=embeddings,
            batch_size=args.batch,
            rebuild=args.rebuild,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED to build index: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if result.get("status") == "up_to_date":
        print(f"raptor index up to date: nodes={result['chunks']} collection={result['collection']}")
    else:
        print(f"raptor index built: nodes={result['chunks']} collection={result['collection']} "
              f"elapsed={result['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
