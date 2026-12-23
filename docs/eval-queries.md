# 评测题库

题库放在仓库根目录 `eval/queries/`（进 git，不放 `data/`）。当前有自动生成的简易题集 `auto50.jsonl`。

## auto50

| 项 | 说明 |
|---|---|
| 文件 | `eval/queries/auto50.jsonl` |
| 数量 | 50 题（person / geo / tech / hist / art 各 10） |
| 来源 | `scripts.make_auto_queries` 从 `data/chunks.jsonl` 中段 chunk 自动生成 |
| 生成模型 | `opencode_go/deepseek-v4.1-flash`（`langchain-litellm` 调用） |
| 语料绑定 | `auto50.manifest.json` 记录 `corpus_sha256`、seed、模型、耗时 |
| 定位 | 简易题集，用于跑通评测流程 / smoke / baseline；**不用于区分 9 个 rung 的高级能力** |

### 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `qid` | string | `a001`–`a050` |
| `type` | string | 固定 `auto` |
| `theme` | string | 五主题之一 |
| `question` | string | 中文问题（自包含，不依赖片段上下文） |
| `gold_answer` | string | 参考答案（来自 chunk 原文事实） |
| `gold_doc_ids` | list[string] | gold 文档 id |
| `gold_chunk_ids` | list[string] | gold chunk id，直接用于 chunk 级 metrics |
| `evidence` | string | gold chunk 内逐字原文子串 |
| `should_abstain` | bool | 本集合全为 `false` |
| `authored` | string | `llm` |

### 生成逻辑

1. 每个主题从不同文档中段选 15 个候选 chunk（文档 chunk 数 ≥2、排除首尾、`len(text) >= 250`、优先含数字）。
2. 并发调用 `opencode_go/deepseek-v4.1-flash`，用 `with_structured_output(QuestionDraft)` 直接得到 `question/answer/evidence`，`temperature=0`。
3. 硬校验：`question` 8–100 字、`answer` ≤80 字、`evidence` 10–60 字且必须是该 chunk 原文子串；失败最多重试 2 次。
4. 每个主题保留前 10 道有效题并去重；不足 50 道则中止且不覆盖旧文件。
5. 写 `eval/queries/auto50.jsonl` 和 `eval/queries/auto50.manifest.json`。

### 已知局限

- 题面点名实体、单跳单 chunk，简单题，预期多数 RAG 都能答对，只适合流程验证和基线。
- LLM 生成的事实题未逐题人工审核，可能存在问法生硬或答案不唯一的情况。
- 换语料或改切块后，`gold_doc_ids` / `gold_chunk_ids` 可能失效，需要重新生成。
