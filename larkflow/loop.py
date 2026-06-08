"""The agentic loop — PERCEIVE → REASON → ACT → OBSERVE → VERIFY (the harness core).

This is the "dumb loop" the model drives: the intelligence is in the LLM, the harness
just manages turns, context (compaction), memory, tool dispatch, and observability.
A single tool failure never aborts the loop (tools return result dicts, never raise).
"""
from __future__ import annotations
import json
from contextlib import nullcontext

from .memory import LayeredMemory
from .compaction import compact
from .tools import ToolRegistry
from .llm import LLMClient


class _NullSpan:
    """Stand-in span when no tracer is wired, so callers can always set `.attrs`."""
    __slots__ = ("attrs",)

    def __init__(self) -> None:
        self.attrs: dict = {}


def _span(tracer, span_name: str, **attrs):
    return tracer.span(span_name, **attrs) if tracer else nullcontext(_NullSpan())


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        memory: LayeredMemory | None = None,
        tracer=None,
        system: str = "You are a tool-using agent. Either call a tool, or give a final answer.",
        budget_tokens: int = 1500,
        max_iters: int = 6,
        summarizer=None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.memory = memory or LayeredMemory()
        self.tracer = tracer
        self.system = system
        self.budget_tokens = budget_tokens
        self.max_iters = max_iters
        # default summarizer is cheap + deterministic; pass an LLM-backed one in production.
        self.summarizer = summarizer or (
            lambda mid: "; ".join(str(m.get("content", ""))[:60] for m in mid)[:300]
        )

    def run(self, goal: str) -> dict:
        mem = self.memory
        mem.add_working("user", goal)
        with _span(self.tracer, "loop", goal=str(goal)[:80]):
            for it in range(self.max_iters):
                # PERCEIVE — assemble context (system + working memory + recalled facts), then compact.
                with _span(self.tracer, "PERCEIVE"):
                    msgs = [{"role": "system", "content": self.system, "pin": True}] + mem.context()
                    facts = mem.recall(str(goal))
                    if facts:
                        msgs.insert(1, {"role": "system", "content": "facts: " + " | ".join(facts), "pin": True})
                    msgs, _ = compact(msgs, self.budget_tokens, summarizer=self.summarizer, tracer=self.tracer)

                # REASON — the model decides: call a tool, or answer.
                with _span(self.tracer, "REASON") as s:
                    resp = self.llm.complete(msgs, tools=self.tools.specs())
                    s.attrs["decided"] = resp.tool_call["name"] if resp.tool_call else "final"

                if resp.tool_call:
                    # ACT — dispatch the tool (failure is contained, not raised).
                    with _span(self.tracer, "ACT", tool=resp.tool_call["name"]):
                        result = self.tools.call(resp.tool_call["name"], resp.tool_call.get("args", {}), tracer=self.tracer)
                    # OBSERVE — write the call + result back into working memory.
                    with _span(self.tracer, "OBSERVE"):
                        mem.add_working("assistant", f"call {resp.tool_call['name']}({resp.tool_call.get('args', {})})")
                        mem.add_working("tool", json.dumps(result, ensure_ascii=False)[:1000])
                    continue

                # VERIFY — accept the final answer (north-star metric reads these spans).
                with _span(self.tracer, "VERIFY") as s:
                    passed = bool(resp.text) and "FAIL" not in str(resp.text)
                    s.attrs["passed"] = passed
                mem.add_working("assistant", str(resp.text))
                return {"output": resp.text, "iters": it + 1, "success": passed}

        return {"output": None, "iters": self.max_iters, "success": False}
