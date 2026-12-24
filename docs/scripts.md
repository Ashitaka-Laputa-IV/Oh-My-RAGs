# 脚本使用说明

所有脚本都通过 `uv run python -m scripts.<name>` 运行，路径默认从 `src/ohmyrags/config.py` 读取（相对仓库根目录定位）。建议按顺序执行：`fetch_wiki` → `prepare_corpus` → `fix_long_sentences` → `build_chunks`。

## `scripts.fetch_wiki`

下载中文维基快照分片（`wikimedia/wikipedia` `20231101.zh` 的 `train-00002-of-00006.parquet`）到 `data/raw/zhwiki-00002.parquet`。目标文件已存在时跳过。

```bash
uv run python -m scripts.fetch_wiki
uv run python -m scripts.fetch_wiki --force --out data/raw/zhwiki-00002.parquet
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--url` | Hugging Face 分片地址 | 自定义下载地址 |
| `--out` | `data/raw/zhwiki-00002.parquet` | 输出文件；先写 `.part` 再改名，避免中断留坏文件 |
| `--force` | 关闭 | 目标已存在时强制重新下载 |

## `scripts.prepare_corpus`

读取 parquet/JSON 原始语料，依次做归一化、规则过滤、转简体、清洗、五主题分类和确定性嵌套抽样，输出 `data/corpus.jsonl` 与 `data/manifest.json`（记录过滤计数、LLM 用量、耗时和成本）。

```bash
# 默认：LLM 分类，抽 1000 篇
uv run python -m scripts.prepare_corpus --size 1000 --classifier llm --workers 24

# 离线：规则分类，不花钱
uv run python -m scripts.prepare_corpus --size 1000 --classifier rule

# 只统计不写文件
uv run python -m scripts.prepare_corpus --size 1000 --dry-run
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--size` | `1000` | 最终保留的文档数，按五主题均分（每类 `size//5`） |
| `--seed` | `42` | 抽样随机种子；相同 seed + 标题得到相同 `doc_id` 和顺序 |
| `--source` | 自动查找 | 输入 parquet 或 JSON 文件；默认取 `data/raw/` 下第一个大于 1MB 的文件 |
| `--out` | `data/corpus.jsonl` | 语料输出路径 |
| `--manifest` | `data/manifest.json` | 运行统计输出路径 |
| `--min-chars` | `800` | 清洗后的最少字符数 |
| `--max-chars` | `4000` | 原始正文的最多字符数 |
| `--per-theme-pool` | `size/5*3` | 每个主题保留的候选池大小，之后按哈希排序取前 `size/5` |
| `--candidate-limit` | `pool*6` | 通过规则过滤的候选上限，达到后停止扫描源文件 |
| `--classifier` | `llm` | 分类方式：`llm` 或 `rule`（离线关键词规则） |
| `--workers` | `8` | LLM 分类并发数 |
| `--llm-model` | `deepseek-v4.1-flash` | LLM 分类模型（自动走 `opencode_go/` provider） |
| `--dry-run` | 关闭 | 只打印统计，不写任何文件 |

LLM 模式通过 `langchain-litellm` 的 `opencode_go/` provider 自动读取 `OPENCODE_GO_API_KEY`（模板见 `.env.example`），无需手填 base URL 或 key。

## `scripts.fix_long_sentences`

原地重写 `data/corpus.jsonl`：把超过 token 上限的句子在中文逗号处拆开并插入换行，保证后续切块能遵守 512-token 上限；未受影响的文档不变。

```bash
uv run python -m scripts.fix_long_sentences
uv run python -m scripts.fix_long_sentences --limit 400
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--corpus` | `data/corpus.jsonl` | 要处理的语料文件（原地覆写，注意备份） |
| `--limit` | `400` | 句子 token 上限；超过则拆分，低于它不改动 |

## `scripts.build_chunks`

用 `DocumentChunker`（chonkie `SentenceChunker`，512 token / overlap 64、`cl100k_base`、分隔符 `。！？；\n`）切分语料，输出 `data/chunks.jsonl` 和 `data/manifest-chunks.json`。写文件前会做完整性自检（覆盖全文、偏移精确、seq 连续、不超大小上限、无重复 id），任何一项失败直接退出且不写文件。

```bash
uv run python -m scripts.build_chunks
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--corpus` | `data/corpus.jsonl` | 输入语料文件 |
| `--out` | `data/chunks.jsonl` | 输出 chunk 文件 |
| `--manifest` | `data/manifest-chunks.json` | 输出统计 manifest（chunk 数、token 分布、重叠统计等） |

切块参数不在命令行里改，统一在 `src/ohmyrags/config.py`：`CHUNK_SIZE`、`CHUNK_OVERLAP`、`ENCODING`、`DELIM`、`INCLUDE_DELIM`。

## `scripts.make_auto_queries`

自动从 `data/chunks.jsonl` 的文档中段 chunk 生成简易评测题，输出 `eval/queries/auto50.jsonl` 和运行记录 `eval/queries/auto50.manifest.json`。它是**简易题集**，用于跑通评测流程和做 baseline，不承担区分 9 个 rung 高级能力的任务。

```bash
# 查看候选 chunk 数量，不调 LLM
uv run python -m scripts.make_auto_queries --dry-run

# 完整生成：五主题各 10 题（默认 workers=2，避免限流）
uv run python -m scripts.make_auto_queries
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--corpus` | `data/corpus.jsonl` | 输入语料 |
| `--chunks` | `data/chunks.jsonl` | 输入 chunk |
| `--out` | `eval/queries/auto50.jsonl` | 输出题库 |
| `--per-theme` | `10` | 每个主题保留的题目数（候选多备 5 个） |
| `--seed` | `42` | 候选抽样种子，固定后候选可复现 |
| `--workers` | `2` | LLM 并发数；并发过高会触发 OpenCode Go 限流 |
| `--model` | `opencode_go/deepseek-v4.1-flash` | 出题模型，走 ChatLiteLLM 的 OpenCode Go 提供商 |
| `--dry-run` | 关闭 | 只选候选并打印数量 |

生成规则：每个主题从不同文档中段（排除首尾 chunk、优先含数字）选候选；用 `llm.with_structured_output(QuestionDraft)` 直接得到 `question/answer/evidence`；硬校验题面 ≤60 字、答案 ≤20 字、evidence 10–40 字、答案逐字出现在 evidence 且 evidence 在 chunk 内、答案不出现在题面；再用 `with_structured_output(Review)` 审校自包含性、唯一性与事实一致性，不合格带审校意见重试一次；每主题保留前 10 道合格题，不足 50 题则中止且不覆盖旧文件。运行前需设置 `OPENCODE_GO_API_KEY`（或 `.env`）。

## `scripts.build_bm25_tokens`

切词 `data/chunks.jsonl` 并缓存到 `data/bm25/tokens.jsonl` + `data/bm25/manifest.json`，供 `ohmyrags.rag.bm25.load_index()` 直接加载，避免每次启动重切语料。

```bash
uv run python -m scripts.build_bm25_tokens
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--chunks` | `data/chunks.jsonl` | 输入 chunk 文件 |
| `--out-dir` | `data/bm25` | 输出目录（含 `tokens.jsonl`、`manifest.json`） |

切词规则、缓存失效条件和加载 API 见 [`bm25.md`](bm25.md)。

## `scripts.build_dense_index`

构建/重建 Chroma dense 向量索引：读取 `data/chunks.jsonl`，通过 `LiteLLMEmbeddings` 调 SiliconFlow `BAAI/bge-m3` 嵌入，写入 `data/chroma/` 和 `data/manifest-dense.json`。

```bash
uv run python -m scripts.build_dense_index
uv run python -m scripts.build_dense_index --rebuild
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--chunks` | `data/chunks.jsonl` | 输入 chunk 文件 |
| `--chroma-dir` | `data/chroma` | Chroma 持久化目录 |
| `--manifest` | `data/manifest-dense.json` | 索引版本/配置 manifest |
| `--batch` | `32` | 每批嵌入并写入的 chunk 数 |
| `--rebuild` | 关闭 | 删除并重建 `chunks` collection |

幂等行为：如果 `data/manifest-dense.json` 与当前 `chunks.jsonl` 的 SHA-256、chunk 数、模型、1024 维、cosine 配置全部匹配，且 Chroma collection 数量一致，再次运行只打印 `already up to date`，**不会调用 embedding API、不会重新嵌入、不会修改索引或 manifest**。
如果 manifest 缺失/不匹配而 collection 已有数据，不带 `--rebuild` 会报错退出，不会覆盖旧索引；只有 `--rebuild` 才会删除 `chunks` collection 并重新嵌入全部 chunk。

需要 `.env` 中的 `SILICONFLOW_API_KEY`；详细存储、校验、查询方式见 [`embeddings.md`](embeddings.md)。

## `scripts.build_contextual`

生成 Contextual Retrieval 的 chunk 定位前缀并（可选）构建独立的 contextual BM25 与 dense 索引。已有 `chunk_id` 会跳过，支持文件级断点续跑。

```bash
uv run python -m scripts.build_contextual --limit 20 --out data/contextual-smoke.jsonl
uv run python -m scripts.build_contextual --index
uv run python -m scripts.build_contextual --index --rebuild
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--chunks` | `data/chunks.jsonl` | 输入 chunk 文件 |
| `--corpus` | `data/corpus.jsonl` | 提供整篇文档上下文 |
| `--out` | `data/contextual.jsonl` | 前缀记录输出路径 |
| `--workers` | `2` | LLM 并发数 |
| `--limit` | `0` | 只处理前 N 个 chunk（0 为全量） |
| `--index` | 关闭 | 同时构建 contextual BM25 与 dense 索引 |
| `--rebuild` | 关闭 | 重建 contextual collection |
| `--bm25-dir` | `data/bm25-contextual` | contextual BM25 缓存目录 |
| `--chroma-dir` | `data/chroma` | Chroma 持久化目录 |
| `--manifest` | `data/manifest-contextual.json` | contextual dense manifest |
| `--collection` | `chunks_contextual` | contextual collection 名 |
| `--batch` | `32` | 写入 Chroma 的批大小 |

详见 [`contextual.md`](contextual.md)。

## `scripts.build_raptor`

聚类叶子嵌入并递归生成 RAPTOR 摘要节点，写出 `data/raptor.jsonl` 并构建 `raptor` Chroma collection。相同 `child_ids` 的已有节点会复用摘要。

```bash
uv run python -m scripts.build_raptor
uv run python -m scripts.build_raptor --limit 20 --per-cluster 5 --levels 1 --out data/raptor-smoke.jsonl --no-index
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--chunks` | `data/chunks.jsonl` | 输入 chunk 文件 |
| `--out` | `data/raptor.jsonl` | 摘要节点输出路径 |
| `--per-cluster` | `9` | 每个摘要簇约包含的节点数 |
| `--levels` | `2` | 摘要树层数 |
| `--workers` | `2` | 摘要 LLM 并发数 |
| `--limit` | `0` | 只取前 N 个 chunk（小样本试跑） |
| `--no-index` | 关闭 | 只写 `raptor.jsonl`，不构建 Chroma |
| `--rebuild` | 关闭 | 重建 `raptor` collection |
| `--chroma-dir` | `data/chroma` | Chroma 持久化目录 |
| `--manifest` | `data/manifest-raptor.json` | 摘要索引 manifest |
| `--collection` | `raptor` | 摘要 collection 名 |
| `--batch` | `32` | 写入 Chroma 的批大小 |

需要 `SILICONFLOW_API_KEY`（叶子与摘要嵌入）和 `OPENCODE_GO_API_KEY`（生成摘要）。详见 [`raptor.md`](raptor.md)。

## `scripts.ask`

单题问答 CLI：支持 r0–r8 与 adaptive，通过计划表流水线检索 + 生成，要求引用 `[n]`。

```bash
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r2_rerank
uv run python -m scripts.ask "增禄的父亲咸成曾任什么官职？" --rung r0_dense --json
uv run python -m scripts.ask "问题" --rung adaptive --qtype global
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `question` | 必填 | 中文问题 |
| `--rung` | `r0_dense` | `r0_dense` / `r1_hybrid` / `r2_rerank` / `r3_hyde` / `r4_multiquery` / `r5_contextual` / `r6_raptor` / `r7_crag` / `r8_agentic` / `adaptive` |
| `--qtype` | 空 | 题型提示（`multi` / `global` / `none` 等），供 adaptive 路由 |
| `--json` | 关闭 | 输出完整 JSON（含 hits/context/usage/latency/trajectory） |

需要 `.env` 中的 `OPENCODE_GO_API_KEY`（ChatLiteLLM OpenCode Go provider）以及 `SILICONFLOW_API_KEY`（dense query embedding / rerank）。详情见 [`generation.md`](generation.md)。

## `scripts.run_eval`

批量评测 rung × query，输出 `per_query.jsonl`、`summary.json`、`leaderboard.md`。

```bash
uv run python -m scripts.run_eval \
  --queries eval/queries/auto50.jsonl \
  --rungs r0_dense,r1_hybrid,r2_rerank,r3_hyde,r4_multiquery,r5_contextual,r6_raptor,r7_crag,r8_agentic,adaptive \
  --workers 2
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--queries` | `eval/queries/auto50.jsonl` | 题库 JSONL |
| `--rungs` | `all` | `all` 或逗号分隔的 rung 名（r0–r8 与 adaptive） |
| `--workers` | `2` | 并发数；过高会触发 OpenCode Go 限流 |
| `--limit` | `0` | 只取前 N 题（smoke） |
| `--skip-judge` | 关闭 | 跳过 LLM judge，只算检索指标 |
| `--out` | `results/<run-name>` | 输出目录 |
| `--run-name` | 自动生成 | 运行名称 |

指标、分母和限制见 [`evaluation.md`](evaluation.md)。

题目字段与使用说明见 [`eval-queries.md`](eval-queries.md)。
