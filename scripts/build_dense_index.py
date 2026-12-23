"""构建/重建 Chroma dense 向量索引。

    uv run python -m scripts.build_dense_index
    uv run python -m scripts.build_dense_index --rebuild
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ohmyrags.config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    DENSE_BATCH_SIZE,
    DENSE_COLLECTION,
    DENSE_MANIFEST_PATH,
    EMBED_DIMENSION,
)
from ohmyrags.rag.dense import (
    DenseIndexError,
    chunks_sha256,
    collection_count,
    collection_space,
    expected_model,
    open_chroma,
    read_jsonl,
)
from ohmyrags.rag.embeddings import build_embeddings


def manifest_matches(manifest: dict, chunks_path: Path, n_chunks: int) -> bool:
    """检查已有 manifest 是否与当前 chunks、模型和距离配置一致。"""
    return (
        manifest.get("chunks_sha256") == chunks_sha256(chunks_path)
        and manifest.get("chunks") == n_chunks
        and manifest.get("collection") == DENSE_COLLECTION
        and manifest.get("model") == expected_model()
        and manifest.get("embedding_model") == expected_model().split("/", 1)[-1]
        and manifest.get("dimension") == EMBED_DIMENSION
        and manifest.get("distance") == "cosine"
    )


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
    started = time.perf_counter()
    chunks = read_jsonl(chunks_path)
    if not chunks:
        raise DenseIndexError(f"chunks 为空：{chunks_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None

    embeddings = embeddings or build_embeddings()
    store = open_chroma(embeddings, chroma_dir)
    existing = collection_count(store)
    if not rebuild and manifest is not None and manifest_matches(manifest, chunks_path, len(chunks)):
        if existing == len(chunks) and collection_space(store) == "cosine":
            return {"status": "up_to_date", **manifest}

    if not rebuild and existing > 0:
        raise DenseIndexError(
            "Chroma collection 已存在但 manifest 缺失或不匹配；"
            "重建：uv run python -m scripts.build_dense_index --rebuild")
    if rebuild and existing > 0:
        store.delete_collection()
        store = open_chroma(embeddings, chroma_dir)

    probe = embeddings.embed_query("维度检查")
    if len(probe) != EMBED_DIMENSION:
        raise DenseIndexError(f"embedding 维度 {len(probe)} != {EMBED_DIMENSION}")

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        docs = [
            Document(
                page_content=row["text"],
                metadata={
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "title": row.get("title", ""),
                    "theme": row.get("theme", ""),
                },
                id=row["chunk_id"],
            )
            for row in batch
        ]
        store.add_documents(docs, ids=[row["chunk_id"] for row in batch])

    final_count = collection_count(store)
    if final_count != len(chunks):
        raise DenseIndexError(f"写入后数量不匹配：{final_count} != {len(chunks)}")
    if collection_space(store) != "cosine":
        raise DenseIndexError(f"collection 距离度量不是 cosine：{collection_space(store)!r}")

    result = {
        "chunks_sha256": chunks_sha256(chunks_path),
        "chunks": len(chunks),
        "collection": DENSE_COLLECTION,
        "model": expected_model(),
        "embedding_model": expected_model().split("/", 1)[-1],
        "dimension": len(probe),
        "distance": "cosine",
        "batch_size": batch_size,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    return result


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
