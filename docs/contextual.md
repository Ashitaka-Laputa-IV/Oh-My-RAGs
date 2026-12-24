# Contextual Retrieval（r5）

为每个 chunk 生成一句 50–100 token 的定位说明（说明它在原文中的位置与主题），把说明拼在 chunk 原文前，再用这份 `contextual_text` 单独构建 BM25 与 Chroma dense 索引。检索侧仍按固定 top-5 / 4,000 token 生成。

## 数据与索引

| 项 | 路径 / 值 |
|---|---|
| 前缀记录 | `data/contextual.jsonl` |
| BM25 缓存 | `data/bm25-contextual/`（`tokens.jsonl` + `manifest.json`） |
| Dense collection | `chunks_contextual`（`data/chroma/` 内） |
| Dense manifest | `data/manifest-contextual.json` |
| 文本字段 | `contextual_text = prefix + "\n" + chunk["text"]` |

`data/contextual.jsonl` 每行字段：`chunk_id / doc_id / title / theme / prefix / contextual_text / usage`。已有 `chunk_id` 在重跑时直接复用，不重复调用 LLM（文件级断点续跑）。

Contextual 的 BM25 与 dense 都使用现有组件，只是传 `text_field="contextual_text"` 并使用独立的 collection / manifest / token 缓存；manifest 仍校验来源文件 SHA-256、行数、collection、嵌入模型、1024 维和 cosine。

## 使用

```bash
# 只生成前缀到独立文件做小样本试跑（默认 workers=2）
uv run python -m scripts.build_contextual --limit 20 --out data/contextual-smoke.jsonl

# 生成缺失前缀并构建 BM25 + dense 索引
uv run python -m scripts.build_contextual --index

# 重建 contextual 索引
uv run python -m scripts.build_contextual --index --rebuild

# 单题
uv run python -m scripts.ask "问题" --rung r5_contextual
```

r5 计划：`retrieve_contextual → fuse_rrf → rerank → generate`。`retrieve_contextual` 在 contextual BM25 与 dense 上各取 `RETRIEVE_TOP_K=10`，RRF 后 rerank top-5 再生成。

## 成本与注意

- 1,000 篇 / 4,736 chunks 需要 4,736 次 LLM 调用；`--workers 2` 下耗时较长，建议先用 `--limit` 检查前缀质量与错误率。
- 中途失败不会丢弃已写入行；重新运行同一命令会继续补齐缺失 chunk。
- 使用 `--limit` 生成的 `contextual.jsonl` 不是完整索引；之后跑全量需要继续生成并加 `--rebuild` 重建 collection/manifest。
- 前缀与 chunk 正文一起进入上下文，因此 `evidence` 子串匹配与 doc 指标仍可用。

## 本次 smoke（2026-12-24）

- 临时目录 2 个 chunk：`build_contextual --limit 2 --index` 生成 2 条前缀、`failed=0`，contextual BM25 + dense 建库成功（0.63s）
- 用临时索引跑 r5：`retrieve_contextual → fuse_rrf → rerank → generate`，正常生成带 `[1]` 引用的中文回答，无异常
- 全量 4,736 chunks 尚未在本机跑完，正式使用前执行 `uv run python -m scripts.build_contextual --index`

## 代码与测试

- `src/ohmyrags/rag/contextual.py`：`build_prefix`、`generate_contextual`、`build_contextual_index`
- `scripts/build_contextual.py`：CLI
- `tests/test_contextual_raptor.py`：离线 fake model / fake embeddings 测试生成、断点续跑、索引校验与检索
