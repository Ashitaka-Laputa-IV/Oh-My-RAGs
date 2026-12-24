"""Contextual Retrieval：为每个 chunk 生成定位前缀，并构建独立 BM25 与 dense 索引。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..config import (
    CHROMA_DIR,
    CONTEXTUAL_BM25_DIR,
    CONTEXTUAL_COLLECTION,
    CONTEXTUAL_DOC_CHARS,
    CONTEXTUAL_MANIFEST_PATH,
    CONTEXTUAL_PATH,
    CONTEXTUAL_WORKERS,
    DENSE_BATCH_SIZE,
)
from .bm25 import build_token_cache
from .dense import build_dense_collection, read_jsonl
from .embeddings import build_embeddings
from .generate import build_chat_model, invoke_text, message_usage

CONTEXTUAL_PROMPT = """下面是维基百科文章《{title}》的全文（或节选）与其中一个片段。
请写一句 50–100 token 的中文说明，指出该片段在全文中的位置与主题，使其脱离全文也能被理解。
只输出这句说明，不要复述原文。

文章：
{doc}

片段：
{chunk}
"""


def build_prefix(row: dict, doc_text: str, *, model=None) -> dict:
    """为单个 chunk 生成定位前缀，返回可追加写入 contextual.jsonl 的记录。"""
    prompt = CONTEXTUAL_PROMPT.format(
        title=row.get("title", ""),
        doc=str(doc_text or "")[:CONTEXTUAL_DOC_CHARS],
        chunk=row["text"],
    )
    message = invoke_text(prompt, model=model)
    text = str(getattr(message, "content", "") or "")
    prefix = text.strip().replace("\n", " ")
    return {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "title": row.get("title", ""),
        "theme": row.get("theme", ""),
        "prefix": prefix,
        "contextual_text": f"{prefix}\n{row['text']}",
        "usage": message_usage(message, prompt, text),
    }


def generate_contextual(
    rows: list[dict],
    docs_by_doc_id: dict[str, str],
    output_path: Path = CONTEXTUAL_PATH,
    *,
    workers: int = CONTEXTUAL_WORKERS,
    limit: int = 0,
    model=None,
) -> dict:
    """并发生成缺失的定位前缀；文件级断点续跑，已有 chunk_id 不重复调用 LLM。"""
    selected = rows[:limit] if limit and limit > 0 else rows
    existing: dict[str, dict] = {}
    if output_path.exists():
        existing = {row["chunk_id"]: row for row in read_jsonl(output_path)}
    todo = [row for row in selected if row["chunk_id"] not in existing]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        output_path.touch()
    written = 0
    errors: list[str] = []
    if todo:
        model = model or build_chat_model()
        with output_path.open("a", encoding="utf-8", newline="\n") as handle:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = {
                    pool.submit(
                        build_prefix,
                        row,
                        docs_by_doc_id.get(row["doc_id"], ""),
                        model=model,
                    ): row
                    for row in todo
                }
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        record = future.result()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{row['chunk_id']}: {type(exc).__name__}: {exc}")
                        continue
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    existing[record["chunk_id"]] = record
                    written += 1

    return {
        "selected": len(selected),
        "cached": len(selected) - len(todo),
        "written": written,
        "failed": len(errors),
        "errors": errors,
        "rows": len(existing),
    }


def contextual_metadata(row: dict) -> dict:
    """Contextual dense collection 的 metadata。"""
    return {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "title": row.get("title", ""),
        "theme": row.get("theme", ""),
        "level": 0,
    }


def build_contextual_index(
    rows_path: Path = CONTEXTUAL_PATH,
    *,
    bm25_dir: Path = CONTEXTUAL_BM25_DIR,
    chroma_dir: Path = CHROMA_DIR,
    manifest_path: Path = CONTEXTUAL_MANIFEST_PATH,
    collection: str = CONTEXTUAL_COLLECTION,
    embeddings=None,
    batch_size: int = DENSE_BATCH_SIZE,
    rebuild: bool = False,
) -> dict:
    """为 contextual.jsonl 构建 BM25 切词缓存和独立 Chroma collection。"""
    rows = read_jsonl(rows_path)
    bm25_manifest = build_token_cache(rows_path, bm25_dir, text_field="contextual_text")
    dense_manifest = build_dense_collection(
        rows,
        source_path=rows_path,
        chroma_dir=chroma_dir,
        manifest_path=manifest_path,
        collection=collection,
        embeddings=embeddings or build_embeddings(),
        text_field="contextual_text",
        id_field="chunk_id",
        metadata_fn=contextual_metadata,
        batch_size=batch_size,
        rebuild=rebuild,
    )
    return {"bm25": bm25_manifest, "dense": dense_manifest}
