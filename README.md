# LarkFlow 🐦 — a lightweight agentic **harness**

> "做出一个 60 分的 agent 太容易了，90 分是另一回事。问的最多的就是 Harness。"
> —— 这就是为这句话写的。LarkFlow 把面试反复追问的 **harness 层**做成 ~700 行可读、可跑、有测试的 Python。

核心 harness 纯标准库（检索向量仅用 numpy），**离线就能跑**（内置 `MockLLM` + `HashEmbedder`，无需 API key、无需下模型）。换 `DeepSeekLLM` / `STEmbedder` 即接真实模型与语义向量。

```bash
python examples/run_demo.py                  # 离线端到端：loop + RAG + 多agent + critic 修订 + trace
python examples/run_researcher_on_files.py   # 真语料 RAG：摄取本项目源码 → 检索作答
python examples/run_semantic_bge.py          # 对比 HashEmbedder vs 真 bge 语义检索（需 sentence-transformers）
pytest -q                                    # 20 个测试全绿（harness 9 + 检索 8 + MCP/eval 3）
```

---

## 为什么是这些模块：市场关键词 → 代码

招聘 JD / 面经反复出现的硬通货，逐个落到一个文件：

| 市场关键词 | 模块 | 它做什么 |
|---|---|---|
| **主循环 / harness** | `larkflow/loop.py` | `PERCEIVE→REASON→ACT→OBSERVE→VERIFY` 的 agentic loop |
| **多 Agent 协同** | `larkflow/agents.py` | planner / executor / critic + supervisor 修订循环 |
| **分层记忆** | `larkflow/memory.py` | working / episodic / semantic，溢出**自动下沉**不丢 |
| **上下文压缩** | `larkflow/compaction.py` | 4 层 **cheapest-first** 级联：截断→丢弃→(最后)LLM 摘要 |
| **容错机制** | `larkflow/resilience.py` | retry / 熔断 / `guarded()`——**单工具失败不终止主循环** |
| **可观测性** | `larkflow/observability.py` | Span/Trace 树 + JSONL 导出 + 任务成功率北极星指标 |
| **沙盒环境** | `larkflow/sandbox.py` | 路径牢笼（防 `../` 逃逸）+ shell 白名单 + 超时 |
| **工具调用** | `larkflow/tools.py` | OpenAI 风格 function-calling + 注册表 |
| **混合检索 / RAG** | `larkflow/retrieval.py` | BM25(稀疏) ⊕ 向量(稠密)，**RRF 融合**；离线 `HashEmbedder`，可换 `STEmbedder`(bge/MiniLM) |
| **语料摄取** | `larkflow/corpus.py` | 文件夹 / **PDF** / MD / TXT → 检索语料（PyMuPDF / pdfplumber / pypdf 任一）|
| **MCP 工具协议** | `larkflow/mcp.py` | JSON-RPC 2.0 server/client + 桥回 ToolRegistry，agent 透明驱动远程 MCP 工具 |
| **eval 闭环** | `larkflow/eval.py` | golden set + LLM-as-Judge → pass-rate 北极星指标 |

## 架构

```
                ┌────────────────── AgentLoop (harness) ──────────────────┐
   goal ─▶ PERCEIVE ─▶ [compaction] ─▶ REASON ─▶ ACT ─▶ OBSERVE ─▶ VERIFY ─▶ done
                │                         │(LLM)   │(tool)   │          │
          LayeredMemory               ToolRegistry │     LayeredMemory   │
          (work/epi/sem)              + Sandbox ◀──┘                     │
                                      + guarded()(容错)            Tracer(spans)
        ┌─────────────── Supervisor (multi-agent) ───────────────┐
   goal ─▶ Planner ─▶ Executor ─▶ Critic ──passed?──▶ done
                ▲                     │ no: feedback
                └──────── re-plan ◀───┘   (bounded revisions)
```

## 两个 Demo（离线确定性运行）

1. **科研助理 agent**（`apps/researcher.py`）——loop + **混合 RAG**：BM25 + 向量经 **RRF 融合**检索本地语料 → 基于片段作答；每次检索都进 trace（记录各文档的 bm25/vec 排名）。
2. **自动剪辑 agent**（`apps/auto_editor.py`）——小云雀同款思路：一句指令 + 转写稿 → planner 选高光、executor 出 EDL、**critic 发现超时退回重剪**，最终给出 ffmpeg 切条命令。

> Demo 2 会真实触发一次 **critic 修订**：第 0 轮贪心选了 34s（超 20s 目标）被打回，第 1 轮收紧到 14s 通过——这正是"多 agent + 容错"的现场。

## 对应面试题怎么答

- **"上下文压缩怎么实现？"** → `compaction.py`：先免费（截断超大工具结果 / 丢旧轮），LLM 摘要兜底——因为摘要要花一次 API。看 `compact()` 的三层。
- **"工具失败了 agent 会挂吗？"** → 不会。`resilience.guarded()` 把异常变成结果 dict 回喂模型，主循环不中断。
- **"怎么观测一个 agent？"** → `observability.py`：Span/Trace 树、每节点状态+耗时、`task_success_rate` 北极星。
- **"多 agent 怎么协同？"** → `agents.py`：Supervisor 模式，critic 不过就带 feedback 重规划。

## 诚实状态（MVP）

- ✅ 真实可跑：loop / 多agent / 分层记忆 / 压缩 / 容错 / 沙盒 / 可观测 / **混合 RAG（BM25+向量+RRF）** / 语料摄取（MD/TXT/PDF）/ **MCP 工具协议** / **eval 闭环**，全部有代码 + 测试（20 个）。**真 bge 语义检索已实测**（dim=384，语义排序明显优于哈希——见 `run_semantic_bge.py`）。
- 🚧 MVP 边界：`MockLLM` 离线驱动 demo（真实模型用 `DeepSeekLLM`）；离线检索用 `HashEmbedder`（真实语义用 `STEmbedder`/bge）；`LangfuseExporter` 是可选真上报，离线本地 `Tracer` 即够用。压缩第 3 层用廉价摘要器占位。自动剪辑 `render()` 用 ffmpeg **真切片+拼接出片**（已实测 46s→14s 成片），`transcribe()` 接 faster-whisper 真转写（待真音频验证）。
- 下一步：eval 闭环（golden set + LLM-as-Judge）、scenedetect 去口癖、MCP 工具接入。（P2 `render()` ffmpeg 真出片已实测；真人声转写待验证）

> 灵感参考 Claude Code 的 harness 设计（cost-aware 压缩、只读并发/写串行、sub-agent 只回传 final message）。本项目为独立实现，非其衍生。
