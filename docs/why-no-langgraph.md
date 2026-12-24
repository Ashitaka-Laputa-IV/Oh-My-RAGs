# 为什么没有沿用 LangGraph 状态机

Baby Rag History 用 LangGraph 的 `StateGraph` 把 9 个 rung 做成“一张图 + 计划表 + dispatch 条件路由”。我们参考了它的计划表思路，但**没有引入 LangGraph**，而是用普通 Python 循环按计划表顺序执行节点。原因如下。

## Baby 的设计是什么

- 每个 rung 是一行计划：如 `r2_rerank: ["retrieve_hybrid", "fuse_rrf", "rerank", "generate"]`
- `plan` 节点产出 `plan` + `cursor`
- `dispatch` 节点读 `plan[cursor]`，条件边路由到下一节点；节点结束 `cursor + 1` 回 `dispatch`
- 9 个 rung 共享节点实现，形成一张 19 节点 / 32 条边的图

这个设计对 Baby 自身是合理的：它需要把 9 个实验放在同一张图里展示、复用节点、生成架构图，并且用统一节点记录成本/延迟/轨迹。

## 我们为什么改掉

### 1. 当前 rung 是线性流水线，图框架没有带来运行时收益

r0–r8 的计划都是固定顺序的节点序列；r7 CRAG 的一次改写重查、r8 Agentic 的最多 4 步循环都在单个节点函数内部用普通 `if`/`for` 完成，没有图级并行分支、checkpoint 恢复或流式中断。用：

```python
for step in RUNGS[rung]:
    NODES[step](state, services)
```

和 LangGraph 的条件路由语义等价，但不需要 `dispatch`、`cursor`、`StateGraph`、条件边映射。

### 2. 代码更少，也更容易读

之前 LangGraph 版本涉及：

- `rag/graph.py`：189 行（节点、dispatch、路由、图编译）
- `rag/state.py`：26 行（TypedDict 状态）
- `rag/pipeline.py`：56 行（入口）

现在合并为 `rag/pipeline.py` 一个文件：节点函数、`NODES` 映射、`run_rung` 计划循环，直接看 `RUNGS[rung]` 就知道一题经过哪些步骤；`trajectory` 只记录实际执行的节点。补齐 r5–r8 与 adaptive 后也只需要增加节点函数和计划表条目，执行器不变。

### 3. 少了依赖和隐式约定

- 去掉 `langgraph` 及若干传递依赖
- 不再维护 `cursor`、`dispatch` 节点和字符串路由映射；节点顺序就是列表顺序
- 状态是普通 dict，节点函数直接读写；没有 reducer、条件边、编译图等额外概念

### 4. 上层接口不受影响

`pipeline.run_rung(question, rung, services=...)` 返回结构不变（`answer/abstained/hits/candidates/context/citations/usage/latency_ms/context_tokens/trajectory`），`scripts/ask.py`、`eval/runner.py`、测试都只依赖这个函数。未来如果确实需要图能力，可以只替换 `pipeline.py` 内部实现，不必改评测引擎。

## 什么时候应该重新考虑 LangGraph

以下需求出现时，引入图框架才划算：

- 需要跨节点的复杂分支状态机（多条改写/回退/弃答路径），且状态转换难以用普通 `if` 表达
- 需要图级 checkpoint、暂停/恢复、人工审批或 human-in-the-loop
- 多路检索需要 LangGraph 原生并行分支和 state reducer
- 需要直接导出/可视化计算图或接入 LangGraph 的流式/持久化生态

当前 r7 的一次重查与 r8 的局部循环已在节点函数内部用 `for`/`if` 完成；在这些图级需求出现前，保持普通 Python 更直接。

## 保留了什么、放弃了什么

保留：

- rung 计划表（`rag/rungs.py`）和共享节点
- adaptive 规则路由（计划表之前选一行）
- 统一 `run_rung` 结果结构
- 统一的 trajectory / usage / latency 记录

放弃：

- LangGraph 计算图可视化（如 Baby 的 `graph.mmd` / `graph.png`）
- LangGraph 的 checkpoint、stream、interrupt、并行分支能力
- 依赖 `StateGraph` 的隐式状态流转

这些取舍是为了当前阶段“代码更少、逻辑更直白、依赖更少”，而不是认为 LangGraph 不好；Baby 的选择适合它当时的展示与实验需求，我们选择了更适合当前规模的最小实现。
