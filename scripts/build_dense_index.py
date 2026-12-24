"""构建/重建 Chroma dense 向量索引。

    uv run python -m scripts.build_dense_index
    uv run python -m scripts.build_dense_index --rebuild
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings

from ohmyrags.config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    DENSE_BATCH_SIZE,
    DENSE_COLLECTION,
    DENSE_MANIFEST_PATH,
)
from ohmyrags.rag.dense import (
    DenseIndexError,
    build_dense_collection,
    collection_manifest_matches,
    read_jsonl,
)
from ohmyrags.rag.embeddings import build_embeddings


def manifest_matches(manifest: dict, chunks_path: Path, n_chunks: int) -> bool:
    """检查已有 manifest 是否与当前 chunks、模型和距离配置一致。"""
    return collection_manifest_matches(manifest, chunks_path, n_chunks, DENSE_COLLECTION)


def build_index(
    chunks_path: Path = CHUNKS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    manifest_path: Path = DENSE_MANIFEST_PATH,
    embeddings: Embeddings | None = None,
    *,
    batch_size: int = DENSE_BATCH_SIZE,
    rebuild: bool = False,
) -> dict:
    """建库（或跳过/重建），成功后写 manifest；返回结果 manifest。"""
    chunks = read_jsonl(chunks_path)
    if not chunks:
        raise DenseIndexError(f"chunks 为空：{chunks_path}")
    return build_dense_collection(
        chunks,
        source_path=chunks_path,
        chroma_dir=chroma_dir,
        manifest_path=manifest_path,
        collection=DENSE_COLLECTION,
        embeddings=embeddings or build_embeddings(),
        batch_size=batch_size,
        rebuild=rebuild,
    )


def main() -> int:
    """CLI 入口：解析参数并建库/重建。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    ap.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    ap.add_argument("--manifest", type=Path, default=DENSE_MANIFEST_PATH)
    ap.add_argument("--batch", type=int, default=DENSE_BATCH_SIZE)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    if not args.chunks.exists():
        print(f"missing chunks: {args.chunks}", file=sys.stderr)
        return 2
    try:
        result = build_index(args.chunks, args.chroma_dir, args.manifest,
                             batch_size=args.batch, rebuild=args.rebuild)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if result.get("status") == "up_to_date":
        print(f"already up to date: chunks={result['chunks']} collection={result['collection']}")
        return 0
    print(f"chunks={result['chunks']} embedding_model={result['embedding_model']} "
          f"dimension={result['dimension']} elapsed={result['elapsed_sec']}s")
    print(f"wrote {args.chroma_dir} and {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
