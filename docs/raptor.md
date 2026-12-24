# RAPTOR 摘要树（r6）

RAPTOR 把叶子 chunk 的嵌入向量聚类，逐簇生成摘要；再用摘要节点递归聚类生成更高层摘要。检索采用折叠树：叶子 dense 与全部摘要节点 dense 各取 top-10，RRF 融合后 rerank top-5 再生成。

## 数据与索引

| 项 | 路径 / 值 |
|---|---|
| 摘要节点 | `data/raptor.jsonl` |
| 摘要 collection | `raptor`（`data/chroma/` 内） |
| 摘要 manifest | `data/manifest-raptor.json` |
| 聚类 | scikit-learn `normalize` + `MiniBatchKMeans`，`random_state=42` |
| 默认参数 | `RAPTOR_LEVELS=2`、`RAPTOR_PER_CLUSTER=9`、`RAPTOR_WORKERS=2` |

`data/raptor.jsonl` 每行字段：`node_id / level / text / child_ids / doc_ids / usage`。`doc_ids` 在每一层都从子节点继续向上汇总，因此高层摘要也可以参与 doc 覆盖率评测。相同 `child_ids` 的已有节点会直接复用摘要，重跑时跳过对应 LLM 调用。

摘要节点写入 Chroma 时 `chunk_id=node_id`、`doc_ids` 用 `|` 连接，`level` 记录层级。叶子嵌入与摘要嵌入都按 `DENSE_BATCH_SIZE=32` 分批调用嵌入接口，避免单次请求过大。

## 检索与评测口径

r6 计划：`retrieve_raptor → rerank → generate`。

- 叶子：基础 dense 索引（`source="raptor_leaf"`）
- 摘要：`raptor` collection（`source="raptor"`）
- 两者 RRF 融合（`RRF_TOP_N=20`），再用原始问题 rerank top-5
- 评测中 RAPTOR 摘要节点（`chunk_id` 以 `raptor:` 开头）按「覆盖 gold 文档」算相关命中，不要求摘要逐字包含 evidence；叶子仍按 evidence 匹配

## 使用

```bash
# 小样本验证（写到独立文件，不覆盖正式路径）
uv run python -m scripts.build_raptor --limit 20 --per-cluster 5 --levels 1 --out data/raptor-smoke.jsonl --no-index

# 全量构建摘要树 + Chroma 索引
uv run python -m scripts.build_raptor

# 重建摘要索引
uv run python -m scripts.build_raptor --rebuild

# 单题
uv run python -m scripts.ask "问题" --rung r6_raptor
```

## 成本与注意

- 全量 4,736 叶子、每簇 9 个约产生 527 个一级摘要和 14 个二级摘要，共约 541 次 LLM 调用；先做小样本验证 prompt 与费用。
- 摘要失败时该簇退化为截断后的原文片段，不中断整棵树。
- 摘要节点不含原始 evidence，命中判定按 gold 文档覆盖计算；不要用 evidence 指标单独否定 r6。
- 需要先用 `build_dense_index` 建好基础叶子 dense 索引。

## 本次 smoke（2026-12-24）

- 临时目录 8 个 chunk、`--per-cluster 4 --levels 2`：生成 3 个摘要节点（2 个一级 + 1 个二级），摘要与 Chroma collection 写入成功（0.66s）
- 用临时索引跑 r6：`retrieve_raptor → rerank → generate`，正常返回回答，无异常
- 全量 4,736 叶子尚未在本机跑完，正式使用前执行 `uv run python -m scripts.build_raptor`

## 代码与测试

- `src/ohmyrags/rag/raptor.py`：`cluster_rows`、`summarize_cluster`、`build_raptor_tree`、`write_raptor_nodes`、`build_raptor_index`
- `scripts/build_raptor.py`：CLI
- `tests/test_contextual_raptor.py`：fake embeddings / fake model 覆盖聚类、递归摘要、复用、Chroma 写入与 doc 覆盖评测
