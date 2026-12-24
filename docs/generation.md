# 生成层与计划表流水线（r0–r8 + adaptive）

实现问答生成、上下文拼装、九档 RAG 计划表与 adaptive 规则路由，以及单题 CLI。

为何采用普通计划表流水线而不是 Baby Rag History 的 LangGraph 状态机，见 [`why-no-langgraph.md`](why-no-langgraph.md)。

## 流程

```text
问题 + rung（或 adaptive）
  ↓
按 RUNGS[rung] 顺序执行节点（retrieve / fuse / rerank / hyde / multi-query /
contextual / raptor / grade / retrieve_agentic / verify / generate）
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
| `r5_contextual` | `retrieve_contextual → fuse_rrf → rerank → generate` |
| `r6_raptor` | `retrieve_raptor → fuse_rrf → rerank → generate` |
| `r7_crag` | `retrieve_hybrid → fuse_rrf → rerank → grade → generate` |
| `r8_agentic` | `retrieve_agentic → rerank → verify → generate` |
| `adaptive` | 按题型/长度规则选择上面一档，再执行它的 plan |

adaptive 规则（`rungs.adaptive_plan`）：

- `qtype=multi` → `r8_agentic`（`type=multi`）
- `qtype in none/no_answer/abstain` → `r7_crag`（`type=no_answer`）
- `qtype=global` → `r6_raptor`（`type=global`）
- 问题长度 > 60 字 → `r4_multiquery`（`long_question`）
- 其他 → `r1_hybrid`（`default`）

`run_rung` 结果会包含 `rung`（调用方请求的名字，adaptive 时也是 `adaptive`）、`routed_rung`（实际执行的档位）和 `route_reason`；adaptive 的 `trajectory` 第一条是 `route`。

## 模块

| 文件 | 职责 |
|---|---|
| `src/ohmyrags/rag/context.py` | `count_tokens`、`build_context`、`extract_citations` |
| `src/ohmyrags/rag/generate.py` | `build_chat_model`、`invoke_text`、`generate_answer`、`GenerationError` |
| `src/ohmyrags/rag/rungs.py` | `RUNGS` 九档计划表、`ADAPTIVE`、`adaptive_plan`、`resolve_rungs` |
| `src/ohmyrags/rag/services.py` | `RAGServices`：懒加载基础/contextual/RAPTOR 索引、rerank 与 model，支持注入 fake |
| `src/ohmyrags/rag/pipeline.py` | 节点函数 + `NODES` 映射 + `run_rung(question, rung, qtype=...)` 计划表执行器 |
| `src/ohmyrags/rag/contextual.py` | Contextual 前缀生成与独立索引构建 |
| `src/ohmyrags/rag/raptor.py` | RAPTOR 聚类、摘要树与摘要索引构建 |
| `scripts/ask.py` | 单题 CLI |
| `scripts/build_contextual.py` | Contextual 索引 CLI |
| `scripts/build_raptor.py` | RAPTOR 索引 CLI |

配置（`config.py` / `.env`）：

- `CHAT_MODEL=opencode_go/deepseek-v4.1-flash`（默认）
- `CHAT_MAX_OUTPUT_TOKENS=1024`、`CHAT_TIMEOUT_SECONDS=90`、`CHAT_MAX_RETRIES=2`
- `TOP_K=5`、`MAX_CONTEXT_TOKENS=4000`
- 检索/融合深度：`RETRIEVE_TOP_K=10`、`RRF_K=60`、`RRF_TOP_N=20`、`MULTI_QUERY_COUNT=3`、`MULTI_QUERY_RRF_TOP_N=10`、`RERANK_TOP_N=5`
- 节点控制：`CRAG_GRADE_TOP_N=6`、`CRAG_GRADE_CHUNK_CHARS=600`、`CRAG_MAX_RETRIES=1`、`AGENTIC_MAX_STEPS=4`
- 索引构建：`CONTEXTUAL_WORKERS=2`、`RAPTOR_LEVELS=2`、`RAPTOR_PER_CLUSTER=9`、`RAPTOR_WORKERS=2`
- 需要 `OPENCODE_GO_API_KEY`；`build_chat_model()` 注入 `x-opencode-session` 路由头

## 行为

- `build_context`：按 hits 顺序最多取 `top_k=5` 条，总 token ≤ 4000；超预算跳过；格式 `[n] （标题）正文`
- `extract_citations`：解析回答里的 `[n]` 映射回 kept hits 的 `chunk_id`，去重保序
- `hyde`：LLM 生成假设答案作为 `query_variants[0]`；多查询改写返回原始问题 + 最多 3 个改写查询
- `retrieve_multi`：每个查询做 hybrid 检索并各自 RRF top10，再交给 `fuse_rrf` 汇总 top20
- `rerank`：始终使用原始问题对 candidates 精排 top5；空候选不调 API
- `retrieve_contextual`：在 contextual dense/BM25 上各取 top-10，再 RRF + rerank
- `retrieve_raptor`：基础 dense 叶子 + RAPTOR 摘要 dense 各取 top-10，交给共享 `fuse_rrf`；没有摘要命中时保留叶子排名
- `grade`（r7）：LLM 判断候选片段相关性并过滤；`verdict="incorrect"` 时改写一次查询重新 hybrid + rerank（最多一次重试），无候选则生成阶段直接「无法回答」
- `retrieve_agentic`（r8）：先用原问题做一次 hybrid 基线检索，再最多 4 步由 LLM 选择 `SEARCH:` 或 `FINAL:`；去重收集候选，再交给共享 `rerank` 用原问题选 top-5
- `verify`（r8）：过滤空文本候选，无有效候选时生成阶段直接「无法回答」
- `generate`：无可用上下文直接返回「无法回答」；保存实际进入上下文的 `hits`
- 异常包装为 `GenerationError` 并对 key 脱敏
- **不做通用 LLM 缓存**；Contextual 与 RAPTOR 只做文件级断点续跑

## 使用

```bash
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r2_rerank
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung adaptive --qtype global
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r0_dense --json
```

运行 r5 / r6 前需要先按 [`contextual.md`](contextual.md)、[`raptor.md`](raptor.md) 构建索引。

## 测试与 smoke

- `tests/test_context.py`、`tests/test_generate.py`
- `tests/test_pipeline.py`：九档计划表解析、r0–r8 节点顺序与行为、CRAG 过滤/重写一次、Agentic 最多 4 步与 `FINAL` 停止、adaptive 路由、HyDE 用假设答案检索但用原问题 rerank、multi-query 4 路检索、usage 累加
- `tests/test_contextual_raptor.py`：Contextual 生成/续跑/索引、RAPTOR 聚类摘要/复用/索引、摘要节点 doc 覆盖评测
