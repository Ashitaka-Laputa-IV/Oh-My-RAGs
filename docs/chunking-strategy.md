# 切块策略

移植自 `baby-rag-history`，逻辑与参数完全一致，只是代码移到 `src/ohmyrags/corpus/` 并补了中文注释。

## 1. 分两步：先修长句，再切块

```text
corpus.jsonl
   │
   ├─ scripts.fix_long_sentences    # 把 >400 token 的长句在中文标点处拆开
   ▼
corpus.jsonl（原地更新）
   │
   ├─ scripts.build_chunks          # chonkie SentenceChunker 切块
   ▼
chunks.jsonl + manifest-chunks.json
```

### 1.1 预处理：拆超长句 `corpus/sentences.py`

- 按 `。！？；\n` 断句（正则 `SENTENCE`）。
- 句子 token 数 ≤ `limit`（默认 400）则原样保留。
- 超过 limit 时，按 `，、：` 切成片段（正则 `SUB`），再贪心拼回不超过 limit 的行，用 `\n` 连接。
- 保留全部标点；未受影响的句子逐字节不变，保证字符偏移和 evidence 片段稳定。
- 阈值 400 小于块上限 512，给切块器留出余量，避免单句超限。

### 1.2 切块：`corpus/chunking.py` 的 `DocumentChunker`

对 chonkie `SentenceChunker` 的薄封装，参数统一放在 `src/ohmyrags/config.py`：

| 参数 | 值 | 说明 |
|---|---|---|
| `CHUNK_SIZE` | 512 | 每块 token 上限 |
| `CHUNK_OVERLAP` | 64 | 相邻块目标重叠 token |
| `ENCODING` | `cl100k_base` | tiktoken 编码，用于计数 |
| `DELIM` | `["。", "！", "？", "；", "\n"]` | 优先断句/断段位置 |
| `INCLUDE_DELIM` | `prev` | 分隔符归入前一块 |

每个 chunk 输出：

| 字段 | 说明 |
|---|---|
| `chunk_id` | `{doc_id}:{seq:03d}`，稳定主键 |
| `doc_id` / `title` / `theme` | 所属文档及冗余元数据 |
| `seq` | 文档内序号，从 0 连续递增 |
| `text` | chunk 文本 |
| `start` / `end` | 在 `doc.text` 中的字符区间，满足 `doc.text[start:end] == text` |
| `tokens` | `cl100k_base` token 数，≤ 512 |
| `chars` | `end - start` |

## 2. 切后自检（`scripts/build_chunks.py`）

写文件前校验，全部通过才落盘；任一失败以退出码 1 中止且不写任何文件：

1. 每篇文档都有 chunk；
2. 首块 `start == 0`，末块 `end == len(doc.text)`，完整覆盖；
3. `seq` 从 0 连续；
4. `doc.text[start:end] == chunk.text`，无偏移漂移；
5. `tokens <= CHUNK_SIZE`；
6. 相邻块无间隙、无乱序（允许 overlap）；
7. `chunk_id` 与 `doc_id` 唯一。

同时把以下统计写入 `manifest-chunks.json`：语料 SHA-256、每篇 chunk 数、每块 token 分布、总 token、有重叠的相邻对数、重叠 token 中位数、各主题 chunk 数、耗时和依赖版本。

## 3. 设计理由

- **按 token 而非字符计数**：和目标模型的上下文预算对齐（全项目统一 top-5 / 4,000 token）。
- **优先句子边界 + 有限重叠**：保持语义完整，同时降低答案恰好落在切缝处被切丢的概率。
- **精确字符偏移**：支撑 evidence R@1 / MRR@10 等证据级评测与引用定位。
- **确定性 + 可复现**：参数、版本和输入哈希都进 manifest，同一语料和依赖版本输出稳定。

## 4. 与 baby-rag-history 对照

| 项 | 是否一致 |
|---|---|
| `DocumentChunker` 实现 | 一致（仅注释改成中文、移动目录） |
| 参数 512 / 64 / `cl100k_base` / 分隔符 / `prev` | 一致 |
| 长句拆分逻辑（400 token、逗号/顿号/冒号、贪心拼行） | 一致 |
| chunk 字段与 id 格式 | 一致 |
| 完整性自检项 | 一致 |
| 当前产物规模 | 本机 1,000 篇 / 4,736 chunks；baby 原记录 4,874 chunks（因 LLM 分类非确定性导致选出的文档不同，不是策略差异） |
