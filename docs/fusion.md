# RRF 融合（Reciprocal Rank Fusion）

把 BM25 和 dense 两路有序结果按排名融合，供后续 rerank 使用。实现来自 `baby-rag-history` 的 `fuse_rrf`，`k=60` 为经典默认值。

## 用法

```python
from ohmyrags.rag.bm25 import load_index as load_bm25
from ohmyrags.rag.dense import DenseIndex
from ohmyrags.rag.fusion import fuse_rrf
from ohmyrags.rag.rerank import rerank_hits

bm25_hits = load_bm25().search(question, k=20)
dense_hits = DenseIndex.load().search(question, k=20)
fused = fuse_rrf(bm25_hits, dense_hits, k=60, top_n=20)
final = rerank_hits(question, fused, top_n=5)
```

签名：

```python
fuse_rrf(*hit_lists: list[dict], k: int = 60, top_n: int = 20) -> list[dict]
```

## 规则

- 对每个列表按传入顺序从 `rank = 1` 开始计分：`score[chunk_id] += 1 / (k + rank)`
- 同一 `chunk_id` 在多路出现时分数累加；同一路内重复的 `chunk_id` 只计一次；缺 `chunk_id` 的 hit 跳过
- 按总分降序排序，取前 `top_n`；同分时保持首次出现的顺序
- 返回新列表，不修改输入；payload 取首次遇到的 hit 副本，写入：
  - `score`：RRF 分数
  - `rank`：融合后 1-based 排名
  - `source`：固定 `"rrf"`
- 边界：空列表返回 `[]`；`top_n <= 0` 返回 `[]`；`k < 0` 抛 `ValueError`

## 代码与测试

- `src/ohmyrags/rag/fusion.py`：`fuse_rrf`（默认 `k=RRF_K=60`、`top_n=RRF_TOP_N=20` 来自 `config.py`）
- `tests/test_fusion.py`：6 个离线测试，覆盖两路融合与分数、重复 id 累加、payload/输入不可变、`top_n`/空输入、单路与 `k` 参数、路内去重与缺 id、非法 `k`

```bash
uv run python -m unittest tests.test_fusion -v
```

## 真实 smoke（2026-12-24）

查询「增禄的父亲咸成曾任什么官职？」，BM25 / dense 各取 k=20：

- BM25 top-20：gold chunk `person-744074a4bc14901f:001` 未进入
- dense top-20：gold 排第 16
- `fuse_rrf(bm25, dense, top_n=20)`：由于两路重叠的文档获得双份 RRF 分数，gold 被挤出融合 top-20
- `rerank_hits` 后前 5 为同文档 `:000`、`:002` 等，gold 未进 top-5

说明 RRF 排序正常，但融合候选窗口（k=20/单路召回深度）会决定 evidence 是否进入下一阶段；后续评测需要调 `k`/`top_n`，不要直接固定 k=20。

## 限制

- 无权重、无额外去重/归一化；标准 RRF 只看排名不看原始分数
- 只做融合，不包含检索和 rerank
