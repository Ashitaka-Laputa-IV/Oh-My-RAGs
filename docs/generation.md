# 生成层与计划表流水线（r0–r4）

实现问答生成、上下文拼装、r0–r4 的计划表流水线与单题 CLI。

为何采用普通计划表流水线而不是 Baby Rag History 的 LangGraph 状态机，见 [`why-no-langgraph.md`](why-no-langgraph.md)。

## 流程

```text
问题 + rung
  ↓
按 RUNGS[rung] 顺序执行节点（retrieve / fuse / rerank / hyde / multi-query / generate）
  ↓
build_context(hits, top_k=5, budget=4000)   # 固定 top-5 / 4000 token
  ↓
GENERATE_PROMPT（只依据资料回答，资料不足回答「无法回答」，引用 [n]）
  ↓
ChatLiteLLM(model="opencode_go/deepseek-v4.1-flash")
  ↓
answer + citations + kept hits + usage + latency + trajectory
```

## rung 计划表

| rung | plan |
|---|---|
| `r0_dense` | `retrieve_dense → generate` |
| `r1_hybrid` | `retrieve_hybrid → fuse_rrf → generate` |
| `r2_rerank` | `retrieve_hybrid → fuse_rrf → rerank → generate` |
| `r3_hyde` | `hyde → retrieve_hybrid → fuse_rrf → rerank → generate` |
| `r4_multiquery` | `rewrite_multi_query → retrieve_multi → fuse_rrf → rerank → generate` |

## 模块

| 文件 | 职责 |
|---|---|
| `src/ohmyrags/rag/context.py` | `count_tokens`、`build_context`、`extract_citations` |
| `src/ohmyrags/rag/generate.py` | `build_chat_model`、`invoke_text`、`generate_answer`、`GenerationError` |
| `src/ohmyrags/rag/rungs.py` | `RUNGS` 计划表、`resolve_rungs` |
| `src/ohmyrags/rag/services.py` | `RAGServices`：懒加载 dense/BM25/rerank/model，支持注入 fake |
| `src/ohmyrags/rag/pipeline.py` | 节点函数 + `NODES` 映射 + `run_rung(question, rung)` 计划表执行器 |
| `scripts/ask.py` | 单题 CLI |

配置（`config.py` / `.env`）：

- `CHAT_MODEL=opencode_go/deepseek-v4.1-flash`（默认）
- `CHAT_MAX_OUTPUT_TOKENS=1024`、`CHAT_TIMEOUT_SECONDS=90`、`CHAT_MAX_RETRIES=2`
- `TOP_K=5`、`MAX_CONTEXT_TOKENS=4000`
- 检索/融合深度：`RETRIEVE_TOP_K=10`、`RRF_K=60`、`RRF_TOP_N=20`、`MULTI_QUERY_COUNT=3`、`MULTI_QUERY_RRF_TOP_N=10`、`RERANK_TOP_N=5`（均在 `config.py`）
- 需要 `OPENCODE_GO_API_KEY`；`build_chat_model()` 注入 `x-opencode-session` 路由头

## 行为

- `build_context`：按 hits 顺序最多取 `top_k=5` 条，总 token ≤ 4000；超预算跳过；格式 `[n] （标题）正文`
- `extract_citations`：解析回答里的 `[n]` 映射回 kept hits 的 `chunk_id`，去重保序
- `hyde`：LLM 生成假设答案作为 `query_variants[0]`；多查询改写返回原始问题 + 最多 3 个改写查询
- `retrieve_multi`：每个查询做 hybrid 检索并各自 RRF top10，再交给 `fuse_rrf` 汇总 top20
- `rerank`：始终使用原始问题对 candidates 精排 top5；空候选不调 API
- `generate`：无可用上下文直接返回「无法回答」；保存实际进入上下文的 `hits`
- 异常包装为 `GenerationError` 并对 key 脱敏
- **不做通用 LLM 缓存**（按要求）
- 当前实现 r0–r4；r5–r8 / adaptive 后续扩展

## 使用

```bash
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r2_rerank
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r0_dense --json
```

## 测试与 smoke

- `tests/test_context.py`、`tests/test_generate.py`
- `tests/test_pipeline.py`：计划表解析、r0–r4 节点顺序、HyDE 使用假设答案检索但用原问题 rerank、multi-query 4 路检索、usage 累加
- 真实 smoke：
  - `r0_dense` → 无法回答（dense top-5 未命中 gold evidence chunk）
  - `r2_rerank` → 无法回答（同文档 `:000` 排第 1，但 gold `:001` 未进上下文）
  - `run_eval --limit 2` r0/r1/r2 与 `--limit 1` r3/r4 全部 `err=0`
