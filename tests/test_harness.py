"""Offline tests for the harness + both demo apps.  Run:  pytest -q"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from larkflow import (  # noqa: E402
    LayeredMemory, compact, est_tokens, retry, guarded,
    MockLLM, LLMResponse, ToolRegistry, AgentLoop, Sandbox, SandboxError,
)
from apps.researcher import ResearchAgent  # noqa: E402
from apps.auto_editor import AutoEditAgent  # noqa: E402


def test_layered_memory_recall():
    m = LayeredMemory()
    m.store_fact("a", "RAG retrieves snippets from a corpus")
    m.store_fact("b", "ffmpeg cuts video clips")
    got = m.recall("how does RAG retrieval work")
    assert got and "RAG" in got[0]


def test_working_overflow_spills_to_episodic():
    m = LayeredMemory(working_capacity=2)
    for i in range(5):
        m.add_working("user", f"msg{i}")
    assert len(m.working) == 2
    assert len(m.episodic) == 3  # nothing silently lost


def test_retry_recovers():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise ValueError("boom")
        return "ok"

    assert retry(flaky, attempts=2) == "ok"


def test_guarded_contains_failure():
    def boom():
        raise RuntimeError("x")

    res = guarded(boom)
    assert res["ok"] is False and "RuntimeError" in res["error"]


def test_compaction_reduces_under_budget():
    msgs = ([{"role": "system", "content": "S", "pin": True}]
            + [{"role": "user", "content": "x" * 400} for _ in range(10)]
            + [{"role": "user", "content": "last"}])
    before = est_tokens(msgs)
    out, fired = compact(msgs, budget_tokens=200)
    assert est_tokens(out) <= before
    assert fired                      # at least one cheapest-first layer fired
    assert out[0].get("pin")          # the pinned system message survived


def test_sandbox_jail(tmp_path):
    sb = Sandbox(str(tmp_path))
    sb.write("a.txt", "hello")
    assert sb.read("a.txt") == "hello"
    try:
        sb.resolve("../escape.txt")
        assert False, "expected SandboxError"
    except SandboxError:
        pass


def test_loop_uses_tool_then_answers():
    reg = ToolRegistry()
    reg.add("echo", lambda text: text, "echo back")

    def policy(messages, tools):
        if any(m["role"] == "tool" for m in messages):
            return LLMResponse(text="done")
        return LLMResponse(tool_call={"name": "echo", "args": {"text": "hi"}})

    out = AgentLoop(MockLLM(policy), reg, max_iters=3).run("say hi")
    assert out["success"] and out["output"] == "done"


def test_researcher_rag():
    out = ResearchAgent().run("compaction 怎么做")
    assert out["success"]
    assert "compaction" in out["output"].lower()


def test_auto_editor_revision_and_duration():
    res = AutoEditAgent(target_seconds=20.0).run("剪高光")
    assert res["passed"]
    assert res["revisions"] >= 1            # critic forced a tighter re-plan
    assert res["edl"]["duration"] <= 20.0
