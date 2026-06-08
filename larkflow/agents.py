"""Multi-agent collaboration — 多 Agent 协同: planner / executor / critic + supervisor.

Supervisor pattern (one of Supervisor / Swarm / Hierarchical):
  planner  → decomposes the goal into tool steps
  executor → runs the steps against the tool registry
  critic   → judges the result; on fail, supervisor re-plans with feedback (bounded).
"""
from __future__ import annotations
import json
from contextlib import nullcontext

from .llm import LLMClient
from .tools import ToolRegistry


def _span(tracer, name: str, **attrs):
    return tracer.span(name, **attrs) if tracer else nullcontext()


def _extract_json(text: str, default):
    """Pull the first balanced JSON array/object out of an LLM reply."""
    if not text:
        return default
    for opener, closer in (("[", "]"), ("{", "}")):
        i = text.find(opener)
        if i < 0:
            continue
        depth = 0
        for j in range(i, len(text)):
            if text[j] == opener:
                depth += 1
            elif text[j] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[i : j + 1])
                    except Exception:
                        break
    return default


class Planner:
    SYSTEM = ('You are a planner. Output ONLY a JSON array of steps; '
              'each step = {"tool": <name>, "args": {...}}.')

    def __init__(self, llm: LLMClient, tracer=None) -> None:
        self.llm, self.tracer = llm, tracer

    def plan(self, goal: str, tools: list[str], feedback: str | None = None) -> list[dict]:
        msgs = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": f"GOAL: {goal}\nTOOLS: {tools}\n"
                                        + (f"PREVIOUS ATTEMPT FAILED, FIX: {feedback}" if feedback else "")},
        ]
        with _span(self.tracer, "planner"):
            resp = self.llm.complete(msgs)
        steps = _extract_json(resp.text, [])
        return steps if isinstance(steps, list) else []


class Executor:
    def __init__(self, registry: ToolRegistry, tracer=None) -> None:
        self.reg, self.tracer = registry, tracer

    def execute(self, steps: list[dict]) -> list[dict]:
        results = []
        with _span(self.tracer, "executor"):
            for st in steps:
                res = self.reg.call(st.get("tool"), st.get("args", {}), tracer=self.tracer)
                results.append({"step": st, "result": res})
        return results


class Critic:
    SYSTEM = 'You are a critic. Reply ONLY JSON {"passed": <bool>, "feedback": "<str>"}.'

    def __init__(self, llm: LLMClient, tracer=None) -> None:
        self.llm, self.tracer = llm, tracer

    def review(self, goal: str, results: list[dict]) -> dict:
        msgs = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": f"GOAL: {goal}\nRESULTS: "
                                        + json.dumps(results, ensure_ascii=False)[:1500]},
        ]
        with _span(self.tracer, "critic") as s:
            resp = self.llm.complete(msgs)
        verdict = _extract_json(resp.text, {"passed": True, "feedback": ""})
        return verdict if isinstance(verdict, dict) else {"passed": True, "feedback": ""}


class Supervisor:
    def __init__(self, llm: LLMClient, registry: ToolRegistry, tracer=None, max_revisions: int = 2) -> None:
        self.registry = registry
        self.tracer = tracer
        self.max_revisions = max_revisions
        self.planner = Planner(llm, tracer)
        self.executor = Executor(registry, tracer)
        self.critic = Critic(llm, tracer)

    def run(self, goal: str) -> dict:
        feedback, history = None, []
        steps, results = [], []
        with _span(self.tracer, "supervisor", goal=str(goal)[:80]):
            for rev in range(self.max_revisions + 1):
                steps = self.planner.plan(goal, self.registry.names(), feedback)
                results = self.executor.execute(steps)
                verdict = self.critic.review(goal, results)
                history.append({"revision": rev, "steps": steps, "results": results, "verdict": verdict})
                if verdict.get("passed"):
                    if self.tracer:
                        self.tracer.event("supervisor.done", revision=rev, passed=True)
                    return {"goal": goal, "passed": True, "revisions": rev,
                            "steps": steps, "results": results, "history": history}
                feedback = verdict.get("feedback", "")
        return {"goal": goal, "passed": False, "revisions": self.max_revisions,
                "steps": steps, "results": results, "history": history}
