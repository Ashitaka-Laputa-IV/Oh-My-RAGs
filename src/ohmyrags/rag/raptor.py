"""RAPTOR：递归聚类叶子并生成摘要节点，构建摘要树 dense collection。"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize

from ..config import (
    CHROMA_DIR,
    DENSE_BATCH_SIZE,
    RAPTOR_COLLECTION,
    RAPTOR_LEVELS,
    RAPTOR_MANIFEST_PATH,
    RAPTOR_PER_CLUSTER,
    RAPTOR_PATH,
    RAPTOR_SUMMARY_CHARS,
    RAPTOR_WORKERS,
)
from .dense import build_dense_collection, read_jsonl
from .embeddings import build_embeddings
from .generate import build_chat_model, invoke_text, message_usage

SUMMARY_PROMPT = """把下面这些中文维基片段合并成一段 150–250 字的摘要。
必须保留实体名、地点、年份与关键数字；不要编造片段里没有的信息。

片段：
{text}
"""


def cluster_rows(vectors: list[list[float]], per_cluster: int, *, seed: int = 42) -> list[list[int]]:
    """用归一化向量和 MiniBatchKMeans 把行号分组，返回确定顺序的簇列表。"""
    if not vectors:
        return []
    matrix = normalize(np.asarray(vectors, dtype=np.float32))
    k = max(1, min(math.ceil(len(matrix) / max(1, per_cluster)), len(matrix)))
    if k == 1:
        return [list(range(len(matrix)))]
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        n_init=3,
        batch_size=min(256, len(matrix)),
    )
    labels = model.fit_predict(matrix)
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    return [groups[label] for label in sorted(groups)]


def summarize_cluster(text: str, *, model=None) -> tuple[str, dict]:
    """调用 LLM 把一个簇里的片段合并成摘要，返回摘要文本与 usage。"""
    prompt = SUMMARY_PROMPT.format(text=text[:RAPTOR_SUMMARY_CHARS])
    message = invoke_text(prompt, model=model)
    content = str(getattr(message, "content", "") or "").strip()
    summary = content or text[:2000]
    return summary, message_usage(message, prompt, summary)


def embed_in_batches(embeddings, texts: list[str], *, batch_size: int = DENSE_BATCH_SIZE) -> list[list[float]]:
    """按 DENSE_BATCH_SIZE 分批调用嵌入模型，避免一次性超限。"""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), max(1, batch_size)):
        vectors.extend(embeddings.embed_documents(texts[start:start + max(1, batch_size)]))
    return vectors


def build_raptor_tree(
    chunks: list[dict],
    embeddings,
    *,
    model=None,
    levels: int = RAPTOR_LEVELS,
    per_cluster: int = RAPTOR_PER_CLUSTER,
    workers: int = RAPTOR_WORKERS,
    existing_rows: list[dict] | None = None,
) -> list[dict]:
    """递归聚类并生成各层摘要节点；child_ids 完全相同的已有节点可直接复用。"""
    if not chunks:
        return []
    model = model or build_chat_model()
    leaves = [
        {"node_id": chunk["chunk_id"], "doc_id": chunk["doc_id"],
         "doc_ids": [chunk["doc_id"]], "text": chunk["text"], "level": 0}
        for chunk in chunks
    ]
    vectors = embed_in_batches(embeddings, [chunk["text"] for chunk in chunks])
    reused = {
        tuple(row.get("child_ids") or []): row
        for row in (existing_rows or [])
        if row.get("child_ids") and row.get("text")
    }

    nodes: list[dict] = []
    current = leaves
    current_vectors = vectors
    for level in range(1, levels + 1):
        groups = cluster_rows(current_vectors, per_cluster)
        if not groups:
            break
        pending: dict[int, tuple[str, list[str], list[str]]] = {}
        results: list[dict | None] = [None] * len(groups)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for label, members in enumerate(groups):
                child_ids = [current[i].get("node_id") or current[i].get("chunk_id") for i in members]
                doc_ids = sorted({
                    doc_id
                    for i in members
                    for doc_id in (current[i].get("doc_ids")
                                   or ([current[i]["doc_id"]] if current[i].get("doc_id") else []))
                })
                cached = reused.get(tuple(child_ids))
                if cached is not None:
                    results[label] = {
                        "node_id": f"raptor:L{level}:{label:04d}",
                        "level": level,
                        "text": cached["text"],
                        "child_ids": child_ids,
                        "doc_ids": doc_ids,
                        "usage": cached.get("usage") or {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
                    }
                    continue
                text = "\n\n".join(current[i]["text"] for i in members)[:RAPTOR_SUMMARY_CHARS]
                pending[label] = (text, child_ids, doc_ids)
            futures = {}
            for label, (text, child_ids, doc_ids) in pending.items():
                future = pool.submit(summarize_cluster, text, model=model)
                futures[future] = (label, doc_ids, child_ids)
            for future in as_completed(futures):
                label, doc_ids, child_ids = futures[future]
                try:
                    summary, usage = future.result()
                except Exception:  # noqa: BLE001
                    text = pending[label][0]
                    summary, usage = text[:2000], {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0}
                results[label] = {
                    "node_id": f"raptor:L{level}:{label:04d}",
                    "level": level,
                    "text": summary,
                    "child_ids": child_ids,
                    "doc_ids": doc_ids,
                    "usage": usage,
                }
        level_nodes = [node for node in results if node is not None]
        nodes.extend(level_nodes)
        current = [
            {"node_id": node["node_id"], "doc_id": "", "doc_ids": node["doc_ids"],
             "text": node["text"], "level": level}
            for node in level_nodes
        ]
        if not current:
            break
        current_vectors = embed_in_batches(embeddings, [node["text"] for node in current])
    return nodes


def write_raptor_nodes(path: Path, nodes: list[dict]) -> None:
    """原子写出 raptor.jsonl，每行一个摘要节点。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for node in nodes:
            handle.write(json.dumps(node, ensure_ascii=False) + "\n")
    tmp.replace(path)


def raptor_metadata(row: dict) -> dict:
    """RAPTOR 摘要节点写入 Chroma 的 metadata。"""
    return {
        "chunk_id": row["node_id"],
        "doc_id": "",
        "doc_ids": "|".join(row.get("doc_ids") or []),
        "title": f"RAPTOR L{row.get('level', 0)}",
        "level": int(row.get("level", 0) or 0),
    }


def build_raptor_index(
    rows_path: Path = RAPTOR_PATH,
    *,
    chroma_dir: Path = CHROMA_DIR,
    manifest_path: Path = RAPTOR_MANIFEST_PATH,
    collection: str = RAPTOR_COLLECTION,
    embeddings=None,
    batch_size: int = DENSE_BATCH_SIZE,
    rebuild: bool = False,
) -> dict:
    """把 raptor.jsonl 的摘要节点写入独立 Chroma collection。"""
    rows = read_jsonl(rows_path)
    return build_dense_collection(
        rows,
        source_path=rows_path,
        chroma_dir=chroma_dir,
        manifest_path=manifest_path,
        collection=collection,
        embeddings=embeddings or build_embeddings(),
        text_field="text",
        id_field="node_id",
        metadata_fn=raptor_metadata,
        batch_size=batch_size,
        rebuild=rebuild,
    )
