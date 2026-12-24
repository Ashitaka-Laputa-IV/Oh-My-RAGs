"""RRF 融合：把 BM25 / dense 等多路有序 hit 列表按排名融合。"""

from __future__ import annotations

from ..config import RRF_K, RRF_TOP_N


def fuse_rrf(*hit_lists: list[dict], k: int = RRF_K, top_n: int = RRF_TOP_N) -> list[dict]:
    """Reciprocal Rank Fusion：score(chunk_id) = Σ 1 / (k + rank)。

    每个列表按传入顺序（rank 从 1 开始）计分；同一 chunk_id 在多路出现时分数累加，
    同一路内重复的 chunk_id 只计一次。返回新列表（按分数降序，前 top_n 条），
    payload 取第一次遇到的 hit 的副本，并写入 score / rank / source="rrf"。
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if top_n <= 0:
        return []

    scores: dict[str, float] = {}
    best: dict[str, dict] = {}
    for hits in hit_lists:
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit.get("chunk_id")
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in best:
                best[chunk_id] = dict(hit)

    ordered = sorted(scores, key=lambda chunk_id: -scores[chunk_id])[:top_n]
    out: list[dict] = []
    for rank, chunk_id in enumerate(ordered, start=1):
        hit = best[chunk_id]
        hit["score"] = scores[chunk_id]
        hit["rank"] = rank
        hit["source"] = "rrf"
        out.append(hit)
    return out
