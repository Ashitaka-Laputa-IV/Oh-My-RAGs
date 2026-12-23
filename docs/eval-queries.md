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
2. 并发调用 `opencode_go/deepseek-v4.1-flash`（`workers=2`，更高并发会触发 OpenCode Go 限流），用 `with_structured_output(QuestionDraft)` 直接得到 `question/answer/evidence`，`temperature=0`、`max_tokens=2000`。
3. 硬校验：题面 8–60 字、答案 ≤20 字、evidence 10–40 字；答案必须逐字出现在 evidence 中；evidence 必须在 chunk 原文中；答案不能出现在题面中；题面不得出现“片段/本文/上述/双方/二人”。
4. LLM 审校：用 `with_structured_output(Review)` 检查题面自包含、答案唯一简练、答案与片段事实一致；不合格时把审校意见附到下一次提示里重写，最多 2 次尝试。
5. 每个主题保留前 10 道通过审校的题并按题面/答案去重；不足 50 道则中止且不覆盖旧文件。
6. 写 `eval/queries/auto50.jsonl` 和 `eval/queries/auto50.manifest.json`。

### 三轮迭代记录

| 轮次 | 改了什么 | 输出指标变化 | 独立审校变化 | 新暴露的问题 |
|---|---|---|---|---|
| R1 | 初版 prompt：要求片段事实、自包含、evidence 为原文子串 | 题面中位 27 / 最大 65 字；答案中位 6 / 最大 27 字；evidence 中位 28 / 最大 49 字；题面含标题 30/50 | 40/50 通过（6 条复检器解析失败；4 条内容不合格：a005/a025 答案重复题干、a023/a043 无说明） | 答案把题干词再塞回去；整句当答案；问法生硬 |
| R2 | 约束题面 ≤60 字、答案 ≤20 字、禁用“片段/本文”；硬校验加答案不在题面、问句/答案去重；evidence 收窄到 10–45 字 | 题面中位 22 / 最大 44 字（-5/-21）；答案中位 5 / 最大 13 字（-1/-14）；evidence 中位 24 / 最大 38 字 | 46/50 通过（+6；1 条解析失败，3 条内容不合格：a007 答案不在 evidence、a018 与片段事实不一致、a035 题面“双方”指代不明） | 答案出现在 evidence 的约束丢失（48/50）；仍有上下文指代和事实一致性问题 |
| R3 | 硬校验要求答案逐字出现在 evidence、题面 ≤60/答案 ≤20/evidence 10–40、禁用“双方/二人”；新增 `Review` 审校链，不合格带审校意见重试一次；`max_tokens` 提到 2000 避免推理吃光输出 | 题面中位 22 / 最大 46 字；答案中位 4 / 最大 13 字；evidence 中位 25.5 / 最大 40 字；含标题降到 21/50；答案在 evidence 回到 50/50 | 48/50 通过（0 条内容不合格；2 条为复检器 JSON 解析失败 a024/a042，人工看无问题） | 复检器自身稳定性；自审同模型仍有盲区（a003/a041 问法偏生硬、a018 上下文歧义残留） |

**提升归因**：

- R2 的提示词/硬校验把“答案整句、超长、重复题干”直接压掉：答案最大长度 27→13 字，题面最大 65→44 字，人工也会觉得更自然。
- R3 增加“答案必须逐字出现在 evidence”和“审校 + 带反馈重试”后，R2 暴露的 3 类内容问题全部消失（审校内容失败 3→0），答案唯一性和证据一致性达到 50/50。
- R3 更强调“直接写实体、不用指代”，题面含标题从 30/50 降到 21/50，少量减轻了标题泄漏；但整体仍是简单题。
- 代价：R3 每条候选可能经历“生成→硬校验→审校→重试”，75 候选淘汰 9 个、耗时 804.6s（R1 约 274s），并发默认改为 2 以避免 OpenCode Go 限流。

最终产物校验：50 题、五主题各 10、问句与答案均唯一、`evidence` 50/50 在对应 chunk 原文内、答案 50/50 在 `evidence` 内、答案均不在题面中、目标 chunk 均在文档非首尾；21/50 题面仍含文档标题（简易题定位所致）。

### 已知局限

- 题面点名实体、单跳单 chunk，简单题，预期多数 RAG 都能答对，只适合流程验证和基线；仍非区分 9 个 rung 高级能力的诊断题集。
- LLM 生成与 LLM 审校使用同一模型，存在共同盲区（如复检中仍残留的弱问法），未逐题人工精修。
- 换语料或改切块后，`gold_doc_ids` / `gold_chunk_ids` 可能失效，需要重新生成。
