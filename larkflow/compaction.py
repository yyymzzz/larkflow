"""Context compaction — cheapest-first cascade (对标 Claude Code 的 4 层级联).

The interview question "上下文溢出/压缩怎么实现" has a good answer: don't summarize
first — summarizing costs an API call. Run the FREE layers first, LLM summary last.

  Layer 1  tool_result_budget   truncate oversized tool outputs        (free)
  Layer 2  context_collapse     drop oldest non-pinned turns           (free)
  Layer 3  auto_compact_llm     LLM-summarize the middle               (paid — last resort)
"""
from __future__ import annotations
from typing import Callable, Optional


def est_tokens(messages: list[dict]) -> int:
    """Crude ~4-chars/token estimate. Good enough to drive the cascade deterministically."""
    return sum(len(str(m.get("content", ""))) for m in messages) // 4


def compact(
    messages: list[dict],
    budget_tokens: int,
    summarizer: Optional[Callable[[list[dict]], str]] = None,
    tracer=None,
) -> tuple[list[dict], list[str]]:
    """Return (compacted_messages, layers_fired). Messages with m['pin']=True survive."""
    fired: list[str] = []
    msgs = [dict(m) for m in messages]

    def fire(layer: str) -> None:
        fired.append(layer)
        if tracer:
            tracer.event("compaction.layer", layer=layer, tokens=est_tokens(msgs))

    # Layer 1 — truncate oversized tool results (cheapest).
    if est_tokens(msgs) > budget_tokens:
        changed = False
        for m in msgs:
            c = str(m.get("content", ""))
            if m.get("role") == "tool" and len(c) > 800:
                m["content"] = c[:600] + f"\n…[truncated {len(c) - 600} chars]"
                changed = True
        if changed:
            fire("tool_result_budget")

    # Layer 2 — drop oldest non-pinned, non-last turns until under budget (free).
    if est_tokens(msgs) > budget_tokens:
        dropset: set[int] = set()
        for i, m in enumerate(msgs):
            if m.get("pin") or i == len(msgs) - 1:
                continue
            if est_tokens([x for j, x in enumerate(msgs) if j not in dropset]) <= budget_tokens:
                break
            dropset.add(i)
        if dropset:
            msgs = [m for j, m in enumerate(msgs) if j not in dropset]
            fire("context_collapse")

    # Layer 3 — LLM summarize the middle (the only paid layer; last resort).
    if est_tokens(msgs) > budget_tokens and summarizer and len(msgs) > 2:
        head, mid, tail = msgs[:1], msgs[1:-1], msgs[-1:]
        summary = summarizer(mid)
        msgs = head + [{"role": "system", "content": f"[compacted] {summary}", "pin": True}] + tail
        fire("auto_compact_llm")

    return msgs, fired
