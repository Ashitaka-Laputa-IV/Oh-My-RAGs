"""题库加载与校验。"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import CHUNKS_PATH

REQUIRED = (
    "qid", "type", "theme", "question", "gold_answer",
    "gold_doc_ids", "gold_chunk_ids", "evidence", "should_abstain",
)


class EvalDataError(ValueError):
    """题库字段缺失、重复或与 chunks 不一致。"""


def read_jsonl(path: Path) -> list[dict]:
    """读取 UTF-8 JSONL（兼容 BOM），跳过空行。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def load_queries(path: Path) -> list[dict]:
    """读取题库 JSONL 并做基础结构检查。"""
    if not path.exists():
        raise EvalDataError(f"queries not found: {path}")
    queries = read_jsonl(path)
    if not queries:
        raise EvalDataError(f"empty queries: {path}")
    seen: set[str] = set()
    for i, q in enumerate(queries, start=1):
        missing = [name for name in REQUIRED if name not in q]
        if missing:
            raise EvalDataError(f"query #{i} missing fields: {', '.join(missing)}")
        qid = str(q["qid"])
        if not qid or qid in seen:
            raise EvalDataError(f"duplicate or empty qid: {qid!r}")
        seen.add(qid)
        if not isinstance(q["should_abstain"], bool):
            raise EvalDataError(f"{qid}: should_abstain must be bool")
        if not isinstance(q["gold_doc_ids"], list) or not isinstance(q["gold_chunk_ids"], list):
            raise EvalDataError(f"{qid}: gold_doc_ids/gold_chunk_ids must be lists")
    return queries


def validate_queries(queries: list[dict], chunks_path: Path | None = CHUNKS_PATH) -> dict[str, dict]:
    """校验 gold 文档/chunk 与 evidence；返回 chunk_id -> chunk 映射。"""
    chunks: dict[str, dict] = {}
    if chunks_path is not None and Path(chunks_path).exists():
        chunks = {c["chunk_id"]: c for c in read_jsonl(Path(chunks_path))}
    for q in queries:
        qid = q["qid"]
        if not str(q["question"]).strip() or not str(q["gold_answer"]).strip():
            raise EvalDataError(f"{qid}: empty question or gold_answer")
        if q["should_abstain"]:
            if q["gold_doc_ids"] or q["gold_chunk_ids"]:
                raise EvalDataError(f"{qid}: abstain query should not have gold docs/chunks")
            continue
        if not q["gold_doc_ids"] or not q["gold_chunk_ids"]:
            raise EvalDataError(f"{qid}: answerable query needs gold docs/chunks")
        if not str(q["evidence"]).strip():
            raise EvalDataError(f"{qid}: answerable query needs evidence")
        if chunks:
            for cid in q["gold_chunk_ids"]:
                chunk = chunks.get(cid)
                if chunk is None:
                    raise EvalDataError(f"{qid}: gold chunk not found: {cid}")
                if chunk["doc_id"] not in q["gold_doc_ids"]:
                    raise EvalDataError(f"{qid}: chunk {cid} doc_id not in gold_doc_ids")
                if q["evidence"] not in chunk["text"]:
                    raise EvalDataError(f"{qid}: evidence not substring of chunk {cid}")
    return chunks
