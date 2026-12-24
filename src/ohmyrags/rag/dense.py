"""Dense 检索：Chroma 持久化向量库 + LangChain 内置 cosine relevance。"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ..config import (
    CHROMA_DIR,
    CHUNKS_PATH,
    DENSE_BATCH_SIZE,
    DENSE_COLLECTION,
    DENSE_MANIFEST_PATH,
    EMBED_DIMENSION,
    EMBED_MODEL,
)
from .embeddings import build_embeddings


class DenseIndexError(RuntimeError):
    """Dense 索引缺失、过期或配置不匹配。"""


def read_jsonl(path: Path) -> list[dict]:
    """读取 UTF-8 JSONL（兼容 BOM），跳过空行。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def chunks_sha256(path: Path) -> str:
    """计算 chunks.jsonl 的 SHA-256，用于判断索引是否对应当前切块。"""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def open_chroma(embeddings: Embeddings, chroma_dir: Path = CHROMA_DIR,
                collection: str = DENSE_COLLECTION) -> Chroma:
    """打开/创建持久化 Chroma collection，距离度量为 cosine。"""
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(chroma_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def collection_count(store: Chroma) -> int:
    """返回 collection 中已有文档数。"""
    return len(store.get(include=[])["ids"])


def collection_space(store: Chroma) -> str | None:
    """读取 Chroma collection 的 HNSW 距离度量配置。"""
    configuration = getattr(store._collection, "configuration", None) or {}
    hnsw = configuration.get("hnsw") or {}
    return hnsw.get("space")


def expected_model() -> str:
    """返回 manifest 中记录的 LiteLLM 模型名（openai/ 前缀）。"""
    return EMBED_MODEL if EMBED_MODEL.startswith("openai/") else f"openai/{EMBED_MODEL}"


def collection_manifest_matches(
    manifest: dict,
    source_path: Path,
    n_rows: int,
    collection: str,
) -> bool:
    """检查已有 manifest 是否与当前来源文件、模型、维度和 collection 一致。"""
    return (
        manifest.get("chunks_sha256") == chunks_sha256(source_path)
        and manifest.get("chunks") == n_rows
        and manifest.get("collection") == collection
        and manifest.get("model") == expected_model()
        and manifest.get("embedding_model") == expected_model().split("/", 1)[-1]
        and manifest.get("dimension") == EMBED_DIMENSION
        and manifest.get("distance") == "cosine"
    )


def default_metadata(row: dict) -> dict:
    """基础 dense 索引的 metadata：chunk_id / doc_id / title / theme。"""
    return {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "title": row.get("title", ""),
        "theme": row.get("theme", ""),
    }


def build_dense_collection(
    rows: list[dict],
    *,
    source_path: Path,
    chroma_dir: Path = CHROMA_DIR,
    manifest_path: Path = DENSE_MANIFEST_PATH,
    collection: str = DENSE_COLLECTION,
    embeddings: Embeddings | None = None,
    text_field: str = "text",
    id_field: str = "chunk_id",
    metadata_fn: Callable[[dict], dict] | None = None,
    batch_size: int = DENSE_BATCH_SIZE,
    rebuild: bool = False,
) -> dict:
    """建库/跳过/重建任意 Chroma dense collection，成功后原子写 manifest。"""
    if not rows:
        raise DenseIndexError(f"待索引行数为空：{source_path}")
    started = time.perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    embeddings = embeddings or build_embeddings()
    store = open_chroma(embeddings, chroma_dir, collection)
    existing = collection_count(store)
    if not rebuild and manifest is not None and collection_manifest_matches(
            manifest, source_path, len(rows), collection):
        if existing == len(rows) and collection_space(store) == "cosine":
            return {"status": "up_to_date", **manifest}

    if not rebuild and existing > 0:
        raise DenseIndexError(
            f"Chroma collection {collection!r} 已存在但 manifest 缺失或不匹配；"
            "重建请加 --rebuild")
    if rebuild and existing > 0:
        store.delete_collection()
        store = open_chroma(embeddings, chroma_dir, collection)

    probe = embeddings.embed_query("维度检查")
    if len(probe) != EMBED_DIMENSION:
        raise DenseIndexError(f"embedding 维度 {len(probe)} != {EMBED_DIMENSION}")

    metadata_fn = metadata_fn or default_metadata
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        ids = [str(row[id_field]) for row in batch]
        docs = [
            Document(
                page_content=str(row[text_field]),
                metadata=metadata_fn(row),
                id=str(row[id_field]),
            )
            for row in batch
        ]
        store.add_documents(docs, ids=ids)

    final_count = collection_count(store)
    if final_count != len(rows):
        raise DenseIndexError(f"写入后数量不匹配：{final_count} != {len(rows)}")
    if collection_space(store) != "cosine":
        raise DenseIndexError(f"collection 距离度量不是 cosine：{collection_space(store)!r}")

    result = {
        "chunks_sha256": chunks_sha256(source_path),
        "chunks": len(rows),
        "collection": collection,
        "model": expected_model(),
        "embedding_model": expected_model().split("/", 1)[-1],
        "dimension": len(probe),
        "distance": "cosine",
        "batch_size": batch_size,
        "text_field": text_field,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    return result


class DenseIndex:
    """Chroma dense 向量索引；命中结果结构与 BM25Index 对齐。"""

    def __init__(self, store: Chroma, chunks: list[dict]) -> None:
        self.store = store
        self.chunks = chunks

    @classmethod
    def load(
        cls,
        chunks_path: Path = CHUNKS_PATH,
        chroma_dir: Path = CHROMA_DIR,
        manifest_path: Path = DENSE_MANIFEST_PATH,
        embeddings: Embeddings | None = None,
        *,
        collection: str = DENSE_COLLECTION,
    ) -> "DenseIndex":
        """校验 manifest 和 collection 后加载；不匹配抛 DenseIndexError。"""
        if not manifest_path.exists():
            raise DenseIndexError("Dense manifest 不存在；先运行对应的建库脚本")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = read_jsonl(chunks_path)
        problems = []
        if manifest.get("chunks_sha256") != chunks_sha256(chunks_path):
            problems.append("chunks_sha256")
        if manifest.get("chunks") != len(chunks):
            problems.append("chunks")
        if manifest.get("collection") != collection:
            problems.append("collection")
        if manifest.get("model") != expected_model():
            problems.append("model")
        if manifest.get("dimension") != EMBED_DIMENSION:
            problems.append("dimension")
        if manifest.get("distance") != "cosine":
            problems.append("distance")
        if problems:
            raise DenseIndexError(
                f"Dense manifest 与当前配置不匹配（{', '.join(problems)}）；"
                "重建对应索引时加 --rebuild")

        store = open_chroma(embeddings or build_embeddings(), chroma_dir, collection)
        if collection_count(store) != len(chunks):
            raise DenseIndexError(
                f"Chroma collection 数量不匹配（{collection_count(store)} != {len(chunks)}）；"
                "重建对应索引时加 --rebuild")
        if collection_space(store) != "cosine":
            raise DenseIndexError(
                f"Chroma collection 距离度量不是 cosine（{collection_space(store)!r}）；"
                "重建对应索引时加 --rebuild")
        return cls(store, chunks)

    def search(self, query: str, k: int = 10, *, source: str = "dense") -> list[dict]:
        """按 Chroma cosine relevance 检索 top-k，返回与 BM25 同构的 hit 列表。"""
        pairs = self.store.similarity_search_with_relevance_scores(query, k=k)
        hits: list[dict] = []
        for rank, (doc, relevance) in enumerate(pairs, start=1):
            meta = doc.metadata or {}
            doc_id = str(meta.get("doc_id", "") or "")
            raw_ids = str(meta.get("doc_ids", "") or "")
            doc_ids = [x for x in raw_ids.split("|") if x] or ([doc_id] if doc_id else [])
            hits.append({
                "chunk_id": str(meta.get("chunk_id", "") or ""),
                "doc_id": doc_id,
                "doc_ids": doc_ids,
                "title": meta.get("title", ""),
                "text": doc.page_content,
                "score": float(relevance),
                "rank": rank,
                "source": source,
                "level": int(meta.get("level", 0) or 0),
            })
        return hits
