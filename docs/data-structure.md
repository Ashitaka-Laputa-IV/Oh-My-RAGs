# 数据结构设计

当前数据全部由语料流水线生成，放在仓库根目录 `data/` 下（已 gitignore，不入库）。所有衍生文件均为 UTF-8 JSONL（每行一个 JSON 对象）或 JSON manifest。

## 文件总览

```text
data/
  raw/
    zhwiki-00002.parquet      # 原始维基快照分片（126,796,358 bytes）
  corpus.jsonl                # 清洗、筛选、分类、抽样后的文档
  manifest.json               # 语料构建统计（过滤、用量、成本、耗时）
  chunks.jsonl                # 切块后的 chunk 记录
  manifest-chunks.json        # 切块统计与校验参数
  bm25/
    tokens.jsonl              # 每个 chunk 的 jieba 切词结果
    manifest.json             # chunks 指纹、tokenizer/依赖版本
```

## 1. 原始分片 `data/raw/zhwiki-00002.parquet`

来源：`wikimedia/wikipedia` 数据集 `20231101.zh` 的 `train-00002-of-00006.parquet`。
`prepare_corpus` 按 2,000 行一批读取，只使用以下列：

| 列 | 用途 |
|---|---|
| `title` | 标题，参与过滤、去重、主题分类、`doc_id` 生成 |
| `text` | 正文，参与过滤、清洗、分类 |
| `url` | 原文链接，原样带入语料 |
| `id` | 读取但当前不落盘 |

## 2. 语料 `data/corpus.jsonl`

每行一篇文档，由 `scripts.prepare_corpus` 写出。

| 字段 | 类型 | 说明 |
|---|---|---|
| `doc_id` | string | 主键，`{theme}-{blake2b(seed:normalize_title(title), 8字节)}`，重新抽样保持稳定 |
| `title` | string | 清洗后的标题（已转简体、去空括号） |
| `theme` | enum | `person` / `geo` / `tech` / `hist` / `art` |
| `text` | string | 清洗后的正文；超长句拆分后原地更新 |
| `chars` | int | `len(text)` 字符数 |
| `url` | string | 原文链接，可为空字符串 |
| `license` | string | 固定 `CC-BY-SA-4.0` |

约束：

- 五主题尽量均分（`--size 1000` 时各 200 篇）。
- `doc_id` 唯一；标题经 `normalize_title`（小写 + 仅保留字母数字）去重。
- 抽样按 `blake2b(seed, "rank", normalize_title(title))` 排序并在主题间交错，任意前缀保持主题均衡；`rank` 只在中间计算，不写入文件。
- 过滤条件：800–4000 字、CJK 字符比例 ≥ 0.3、标题黑名单（列表/消歧义/车站等）、非消歧义页。

示例：

```json
{"doc_id": "person-744074a4bc14901f", "title": "增禄", "theme": "person", "text": "增禄，字学亭……", "chars": 864, "url": "https://zh.wikipedia.org/wiki/…", "license": "CC-BY-SA-4.0"}
```

## 3. 语料 manifest `data/manifest.json`

记录本次 `prepare_corpus` 运行的可复现信息：

| 字段 | 说明 |
|---|---|
| `source` | 输入的原始分片路径 |
| `dataset` | 数据集标识，parquet 为 `wikimedia/wikipedia` |
| `seed` / `size` / `themes` | 种子、最终文档数、各主题计数 |
| `filters` | `min_chars`、`max_chars`、`exclude_title` 列表 |
| `normalization` | 固定 `zhconv zh-cn` |
| `classifier` / `llm_model` | `llm` 或 `rule`；规则模式模型为 `null` |
| `scanned_rows` | 实际扫描的原始行数 |
| `rejected` | 各过滤原因的计数（`too_short`、`too_long`、`not_chinese`、`title_blacklist`、`no_theme`、`duplicate` 等） |
| `elapsed_sec` | 构建耗时（秒） |
| `llm_usage` | `calls`、`failed`、`prompt_tokens`、`completion_tokens`（真实用量） |
| `cost_usd` | 按 token 单价估算的成本（美元） |
| `created_at` | UTC ISO8601 时间 |

## 4. 切块 `data/chunks.jsonl`

每行一个 chunk，由 `scripts.build_chunks` 写出；顺序与语料中的文档、文档内 `seq` 一致。

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunk_id` | string | 主键，`{doc_id}:{seq:03d}` |
| `doc_id` | string | 所属文档，对应 `corpus.jsonl.doc_id` |
| `title` / `theme` | string | 从文档冗余携带，便于直接过滤/展示 |
| `seq` | int | 文档内序号，从 0 连续递增 |
| `text` | string | chunk 文本 |
| `start` / `end` | int | 在 `doc.text` 中的字符区间（左闭右开），满足 `doc.text[start:end] == text` |
| `tokens` | int | 用 `cl100k_base` 计算的 token 数，上限 `CHUNK_SIZE=512` |
| `chars` | int | `end - start` |

约束（自检不通过则中止且不写文件）：

- 每篇文档的 chunks 覆盖全文：`chunks[0].start == 0` 且 `chunks[-1].end == len(doc.text)`。
- `seq` 连续；相邻 chunk 单调不重叠乱序，允许按 `chunk_overlap=64` 重叠。
- `start/end` 与 `text` 精确对应，无 offset 漂移。
- `chunk_id`、`doc_id` 均唯一。

示例：

```json
{"chunk_id": "person-744074a4bc14901f:000", "doc_id": "person-744074a4bc14901f", "title": "增禄", "theme": "person", "seq": 0, "text": "增禄，字学亭……", "start": 0, "end": 384, "tokens": 490, "chars": 384}
```

## 5. 切块 manifest `data/manifest-chunks.json`

记录输入指纹、切块参数和分布统计：

| 字段 | 说明 |
|---|---|
| `corpus` / `corpus_sha256` | 输入语料绝对路径及 SHA-256，用于确认 chunk 对应哪版语料 |
| `chunk_size` / `chunk_overlap` | `512` / `64` |
| `encoding` / `delim` / `include_delim` | `cl100k_base`、`["。","！","？","；","\n"]`、`prev` |
| `docs` / `chunks` | 文档数 / chunk 总数 |
| `chunks_per_doc` | 每篇 chunk 数的 min / median / max |
| `tokens_per_chunk` | 每块 token 数的 min / median / max |
| `total_tokens` | 所有 chunk 的 token 总和 |
| `overlap_pairs` | `[有重叠的相邻对数, 相邻对总数]` |
| `overlap_tokens_median` | 相邻重叠 token 数的中位数 |
| `theme_chunks` | 各主题的 chunk 计数 |
| `elapsed_sec` | 切块耗时（秒） |
| `python_version` / `chonkie_version` / `tiktoken_version` | 运行环境版本 |

## 6. 当前规模（本次运行）

| 项 | 值 |
|---|---:|
| 原始分片 | 126,796,358 bytes |
| 文档 | 1,000（五主题各 200） |
| chunks | 4,736 |
| 总 tokens | 2,072,091 |
| 每篇 chunks（min/median/max） | 2 / 4 / 12 |
| 每块 tokens（min/median/max） | 19 / 479 / 512 |
| 重叠 token 中位数 | 45 |

## 7. 与后续 eval 的衔接（规划）

当前只落地语料层。后续评测集与运行结果建议沿用独立目录（例如 `eval/`、`results/`），通过 `doc_id` / `chunk_id` 引用这里的文档和 chunk，不直接修改 `corpus.jsonl` / `chunks.jsonl`，以保持语料指纹稳定。

## 8. BM25 token 缓存 `data/bm25/`

由 `scripts.build_bm25_tokens` 生成，详见 [`bm25.md`](bm25.md)。

| 文件 | 说明 |
|---|---|
| `tokens.jsonl` | 每行 `{"chunk_id", "tokens"}`，顺序与 `chunks.jsonl` 一致 |
| `manifest.json` | `chunks_sha256`、`chunks`、`total_tokens`、`tokenizer`、`jieba_version`、`rank_bm25_version`、`elapsed_sec`、`created_at` |

`load_index()` 会校验 manifest 中的 `chunks_sha256`、tokenizer 与两个依赖版本；不一致直接报错，要求重跑构建脚本。

## 9. Dense 向量索引 `data/chroma/` + `data/manifest-dense.json`

由 `scripts.build_dense_index` 生成，详见 [`embeddings.md`](embeddings.md)。

| 路径 | 说明 |
|---|---|
| `data/chroma/` | Chroma 本地持久化（SQLite + HNSW）；collection `chunks`；HNSW space cosine；每条 id=`chunk_id`，document=`chunk["text"]`，metadata=`{chunk_id, doc_id, title, theme}`，另存 1024 维 embedding |
| `data/manifest-dense.json` | `chunks_sha256`、`chunks`、`collection`、`model`、`embedding_model`、`dimension`、`distance`、`batch_size`、`elapsed_sec`、`created_at` |

cosine 分数不存储；查询时由 Chroma 按 collection 配置计算，LangChain `similarity_search_with_relevance_scores()` 返回 0–1 relevance。
