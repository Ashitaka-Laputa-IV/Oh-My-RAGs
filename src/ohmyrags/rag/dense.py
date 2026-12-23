"""Dense 检索：Chroma 持久化向量库 + LangChain 内置 cosine relevance。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from ..config import (
    CHROMA_DIR,
    CHUNKS_PATH,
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
    ) -> "DenseIndex":
        """校验 manifest 和 collection 后加载；不匹配抛 DenseIndexError。"""
        if not manifest_path.exists():
            raise DenseIndexError("Dense manifest 不存在；先运行：uv run python -m scripts.build_dense_index")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = read_jsonl(chunks_path)
        problems = []
        if manifest.get("chunks_sha256") != chunks_sha256(chunks_path):
            problems.append("chunks_sha256")
        if manifest.get("chunks") != len(chunks):
            problems.append("chunks")
        if manifest.get("collection") != DENSE_COLLECTION:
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
                "重建：uv run python -m scripts.build_dense_index --rebuild")

        store = open_chroma(embeddings or build_embeddings(), chroma_dir)
        if collection_count(store) != len(chunks):
            raise DenseIndexError(
                f"Chroma collection 数量不匹配（{collection_count(store)} != {len(chunks)}）；"
                "重建：uv run python -m scripts.build_dense_index --rebuild")
        if collection_space(store) != "cosine":
            raise DenseIndexError(
                f"Chroma collection 距离度量不是 cosine（{collection_space(store)!r}）；"
                "重建：uv run python -m scripts.build_dense_index --rebuild")
        return cls(store, chunks)

    def search(self, query: str, k: int = 10) -> list[dict]:
        """按 Chroma cosine relevance 检索 top-k，返回与 BM25 同构的 hit 列表。"""
        pairs = self.store.similarity_search_with_relevance_scores(query, k=k)
        hits: list[dict] = []
        for rank, (doc, relevance) in enumerate(pairs, start=1):
            meta = doc.metadata or {}
            hits.append({
                "chunk_id": meta.get("chunk_id", ""),
                "doc_id": meta.get("doc_id", ""),
                "title": meta.get("title", ""),
                "text": doc.page_content,
                "score": float(relevance),
                "rank": rank,
                "source": "dense",
            })
        return hits
