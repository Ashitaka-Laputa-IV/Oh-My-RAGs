"""BM25 检索：jieba 切词 + rank_bm25，token 缓存存 data/bm25/。"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from ..config import BM25_DIR, BM25_MANIFEST_PATH, BM25_TOKENS_PATH, CHUNKS_PATH

TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")
TOKENIZER = r"jieba.lcut + [\w\u4e00-\u9fff]+"


class BM25CacheError(RuntimeError):
    """token 缓存缺失、过期或与 chunks 不一致。"""


def tokenize(text: str) -> list[str]:
    """jieba 精确模式切词，丢弃空白和纯标点 token（与 Baby Rag History 一致）。"""
    return [t for t in jieba.lcut(text) if TOKEN_RE.search(t)]


def chunks_sha256(path: Path) -> str:
    """计算 chunks.jsonl 的 SHA-256，用于判断 token 缓存是否对应同一版切块。"""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build_token_cache(
    chunks_path: Path = CHUNKS_PATH,
    out_dir: Path = BM25_DIR,
    *,
    tokens_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """切词全部 chunks 并原子写出 tokens.jsonl + manifest.json，返回 manifest。"""
    tokens_path = tokens_path or out_dir / BM25_TOKENS_PATH.name
    manifest_path = manifest_path or out_dir / BM25_MANIFEST_PATH.name
    started = time.perf_counter()
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8-sig").splitlines()
              if line.strip()]
    rows = [{"chunk_id": row["chunk_id"], "tokens": tokenize(row["text"])} for row in chunks]

    tokens_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tokens_path.with_name(tokens_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(tokens_path)

    manifest = {
        "chunks_sha256": chunks_sha256(chunks_path),
        "chunks": len(rows),
        "total_tokens": sum(len(row["tokens"]) for row in rows),
        "tokenizer": TOKENIZER,
        "jieba_version": version("jieba"),
        "rank_bm25_version": version("rank-bm25"),
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _cache_mismatch(chunks_path: Path, manifest: Mapping) -> str | None:
    """返回缓存失效原因；全部匹配则返回 None。"""
    expected = {
        "chunks_sha256": chunks_sha256(chunks_path),
        "tokenizer": TOKENIZER,
        "jieba_version": version("jieba"),
        "rank_bm25_version": version("rank-bm25"),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            return f"{key} mismatch (cache={manifest.get(key)!r}, current={value!r})"
    return None


class BM25Index:
    """内存 BM25 索引；tokens 来自本地缓存，查询时才切 query。"""

    def __init__(self, chunks: list[dict], tokens: list[list[str]]) -> None:
        self.chunks = chunks
        self.tokens = tokens
        self._bm25 = BM25Okapi(tokens)

    def search(self, query: str, k: int = 10) -> list[dict]:
        """返回按 BM25 分数降序的前 k 个 chunk；分数 <=0 不返回。"""
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[dict] = []
        for i in order:
            score = float(scores[i])
            if score <= 0:
                break
            row = self.chunks[i]
            out.append({
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "title": row.get("title", ""),
                "text": row["text"],
                "score": score,
                "rank": len(out) + 1,
                "source": "bm25",
            })
            if len(out) >= k:
                break
        return out


def load_index(
    chunks_path: Path = CHUNKS_PATH,
    tokens_path: Path = BM25_TOKENS_PATH,
    manifest_path: Path = BM25_MANIFEST_PATH,
) -> BM25Index:
    """校验缓存指纹和版本后加载本地 tokens 构建 BM25Index；失效则抛 BM25CacheError。"""
    if not manifest_path.exists() or not tokens_path.exists():
        raise BM25CacheError(
            "BM25 缓存不存在；先运行：uv run python -m scripts.build_bm25_tokens")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reason = _cache_mismatch(chunks_path, manifest)
    if reason:
        raise BM25CacheError(
            f"BM25 缓存已过期（{reason}）；重新运行：uv run python -m scripts.build_bm25_tokens")
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8-sig").splitlines()
              if line.strip()]
    rows = [json.loads(line) for line in tokens_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != len(chunks) or any(row["chunk_id"] != chunk["chunk_id"]
                                      for row, chunk in zip(rows, chunks)):
        raise BM25CacheError("BM25 缓存与 chunks 未对齐；重新运行：uv run python -m scripts.build_bm25_tokens")
    return BM25Index(chunks, [row["tokens"] for row in rows])
