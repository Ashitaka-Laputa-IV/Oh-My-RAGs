# 评测协议与指标

## 题库

读取 `eval/queries/*.jsonl`，字段校验见 `src/ohmyrags/eval/schema.py`：

- 必填：`qid/type/theme/question/gold_answer/gold_doc_ids/gold_chunk_ids/evidence/should_abstain`
- `qid` 唯一
- 可答题：gold 文档/chunk 存在，`evidence` 必须在 gold chunk 原文内，且 chunk 的 `doc_id` 属于 `gold_doc_ids`
- 弃答题：`should_abstain=true` 且无 gold 文档/chunk

当前使用 `eval/queries/auto50.jsonl`（50 道自动生成简易题）跑通流程和 baseline；它题面简单、区分度有限，后续另建诊断题库。

## 指标（`src/ohmyrags/eval/metrics.py`）

| 指标 | 定义 |
|---|---|
| `accuracy`（可答 acc） | 可答题中 judge 判正确的比例 |
| `abstain_accuracy` | 弃答题中正确弃答的比例 |
| `evidence_recall@1/@3/@5` | gold `evidence` 是否进入最终 top-k 上下文（空白归一化 + 前 12 字兜底）；RAPTOR 摘要节点按覆盖 gold 文档算命中 |
| `doc@1` | 第一个命中是否来自 gold 文档 |
| `doc_recall@1/@3/@5` | 任一 gold 文档是否进入 top-k |
| `doc_all@5` | 所有 gold 文档是否都在前 5 |
| `mrr@10` | gold evidence（或覆盖 gold 文档的 RAPTOR 摘要）第一次出现排名的倒数 |
| `ndcg@10` | 二值相关性下的 nDCG |
| `cost_usd` | `tokens_in×$0.15/M + tokens_out×$0.60/M`（embedding/rerank 免费记 0） |
| `usd_cold_per_query` | 平均单题成本（当前无 LLM 缓存） |
| `p50_ms` / `p95_ms` | 单题端到端延迟分位数 |
| `composite` | `100 × (0.50×accuracy + 0.30×evidence_recall@1 + 0.20×mrr@10) / (1 + 100×usd_cold_per_query)` |

- `N/A` 表示无对应 gold 或未 judge，**不是 0 分**
- 比例指标带 Wilson 95% CI（`accuracy_ci`、`abstain_accuracy_ci`、`evidence_recall@1_ci`）
- 失败题（`error`）从所有分母剔除；judge 失败记 `judge_error` 且 `correct=None`，不进可答分母
- RAPTOR 摘要节点（`chunk_id` 以 `raptor:` 开头）按「覆盖 gold 文档」算相关；叶子仍按 evidence 匹配
- 可评测 rung：`r0_dense`–`r8_agentic` 与 `adaptive`；adaptive 记录实际路由 `routed_rung` 与 `route_reason`

## Judge（`src/ohmyrags/eval/judge.py`）

- `ChatLiteLLM.with_structured_output(JudgeVerdict)`，输出 `correct + reason`
- prompt 只给 `question / gold_answer / answer`，不给 gold_doc_ids
- 回答为空或以「无法回答」开头直接判错，不调用 judge
- 异常包装为 `JudgeError` 并脱敏 key
- 暂未做 A/B 对调校准与人工抽检

## Runner 与报告（`eval/runner.py`, `eval/report.py`）

```bash
uv run python -m scripts.run_eval \
  --queries eval/queries/auto50.jsonl \
  --rungs r0_dense,r1_hybrid,r2_rerank,r3_hyde,r4_multiquery,r5_contextual,r6_raptor,r7_crag,r8_agentic,adaptive \
  --workers 2
```

输出到 `results/<run-name>/`：

- `per_query.jsonl`：每题每 rung 的回答、hits、usage、延迟、指标
- `summary.json`：`run_name / meta / rungs`，每个 rung 的指标汇总
- `leaderboard.md`：中文排行榜（综合、err、可答 acc+CI、弃答 acc、evidence R@1/R@3/R@5、doc@5、doc all@5、MRR、cold $/q、p50/p95）

常用参数：`--limit N`（小规模 smoke）、`--skip-judge`（只跑检索/不调用 judge）、`--out`（自定义输出目录）、`--run-name`。

## 已知限制

- `auto50` 太简单，可能所有 rung 高分；不能据此下能力结论
- 无 LLM 缓存，全量重复跑会重复调用 API；开发阶段用 `--limit` 控制
- 样本小；judge 单模型、未校准；错误信息只做基础脱敏
- r5 / r6 需要先构建 contextual / RAPTOR 索引，见 [`contextual.md`](contextual.md) 与 [`raptor.md`](raptor.md)
- RAPTOR 摘要不含原始 evidence，按 gold 文档覆盖判定命中；这和叶子 evidence 指标口径不同
