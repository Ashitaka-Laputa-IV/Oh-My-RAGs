# 生成层（Context + ChatLiteLLM + 单题 CLI）

P1 目标：让 `r0_dense` 第一次端到端回答一个问题：dense top-k → 上下文拼装 → `ChatLiteLLM` 生成 → citations。

## 流程

```text
问题
  ↓
DenseIndex.search(question, k=10)
  ↓
build_context(hits, top_k=5, budget=4000)   # 固定 top-5 / 4000 token
  ↓
GENERATE_PROMPT（只依据资料回答，资料不足回答「无法回答」，引用 [n]）
  ↓
ChatLiteLLM(model="opencode_go/deepseek-v4.1-flash")
  ↓
answer + citations + kept hits + usage + latency
```

## 模块

| 文件 | 职责 |
|---|---|
| `src/ohmyrags/rag/context.py` | `count_tokens`（tiktoken cl100k_base）、`build_context`、`extract_citations` |
| `src/ohmyrags/rag/generate.py` | `build_chat_model`、`generate_answer`、`GenerationError` |
| `src/ohmyrags/rag/pipeline.py` | `run_rung(question, rung="r0_dense")` 统一入口（P3 接 LangGraph） |
| `scripts/ask.py` | 单题 CLI |

配置（`config.py` / `.env`）：

- `CHAT_MODEL=opencode_go/deepseek-v4.1-flash`（默认）
- `CHAT_MAX_OUTPUT_TOKENS=1024`、`CHAT_TIMEOUT_SECONDS=90`、`CHAT_MAX_RETRIES=2`
- `TOP_K=5`、`MAX_CONTEXT_TOKENS=4000`
- 需要 `OPENCODE_GO_API_KEY`；`build_chat_model()` 会注入 `x-opencode-session` 路由头（缺失时生成临时 session）

## 行为

- `build_context`：按 hits 顺序最多取 `top_k=5` 条，总 token ≤ 4000；单条超预算跳过；格式 `[n] （标题）正文`
- 无可用上下文/空 hits：直接返回「无法回答」，不调用 LLM
- 生成结果以「无法回答」开头时视为 `abstained=True`，`citations=[]`
- `extract_citations`：解析回答里的 `[1]`/`[2]`，映射回 `kept_hits` 的 `chunk_id`，去重保序
- LLM 异常包装为 `GenerationError`，错误信息中对 key 脱敏
- **暂不做通用 LLM 缓存**（按当前决定）

## 使用

```bash
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r0_dense
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r0_dense --json
```

## 测试与 smoke

- `tests/test_context.py`：top_k/budget 截断、跳过超预算、空输入、无标题格式、citation 解析
- `tests/test_generate.py`：正常回答+citations、无法回答、空 hits 不调 LLM、异常脱敏、`run_rung` 调用 dense k=10 与参数校验
- 真实 smoke（`增禄的父亲咸成曾任什么官职？`）：
  - r0_dense 返回 `无法回答`（预期：dense top-5 命中同文档 `:000`/`:002`，未命中 gold evidence chunk `:001`）
  - `context_tokens=1975`、latency 约 3.5s

## 限制

- 当前只有 `r0_dense`；r1–r4 在 P3 通过 LangGraph 接入
- 无 judge / metrics / results 输出（P2）；无 LLM 缓存
- ChatLiteLLM 的 OpenCode Go provider 需要 `x-opencode-session`，已由 `build_chat_model` 统一处理
