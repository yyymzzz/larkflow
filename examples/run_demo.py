"""Offline end-to-end demo — runs both agent apps with MockLLM and prints traces.

    python examples/run_demo.py

No API key needed. Demonstrates the loop, RAG, multi-agent, the critic revision,
and observability (trace tree + task-success-rate), all offline & deterministic.
"""
import os
import sys

# Windows consoles default to GBK; force UTF-8 so trace bullets (•), arrows (→) and CJK print cleanly.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from larkflow import Tracer  # noqa: E402
from apps.researcher import ResearchAgent  # noqa: E402
from apps.auto_editor import AutoEditAgent  # noqa: E402


def main() -> None:
    print("=" * 66)
    print("DEMO 1 — Research agent  (PERCEIVE→…→VERIFY loop + RAG)")
    print("=" * 66)
    t1 = Tracer()
    out = ResearchAgent(tracer=t1).run("agent harness 的 compaction 怎么做？")
    print("Q: agent harness 的 compaction 怎么做？")
    print("A:", out["output"])
    print(f"[success={out['success']} iters={out['iters']} task_success_rate={t1.task_success_rate}]")
    print("--- trace ---")
    print(t1.summary())

    print()
    print("=" * 66)
    print("DEMO 2 — Auto-editing agent  (planner/executor/critic + revision)")
    print("=" * 66)
    t2 = Tracer()
    a = AutoEditAgent(target_seconds=20.0, tracer=t2)
    res = a.run("把这期视频剪成高光，突出 RAG 和 agent")
    print(f"[passed={res['passed']} revisions={res['revisions']}  (critic forced a tighter re-cut)]")
    print(f"EDL duration = {res['edl']['duration']}s  (target 20s)")
    print("ffmpeg commands:")
    for c in res["edl"]["ffmpeg"]:
        print("   ", c)
    print("--- trace (note: revision 0 fails, revision 1 passes) ---")
    print(t2.summary())

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace_auto_editor.jsonl")
    t2.to_jsonl(out_path)
    print("\nwrote trace ->", out_path)


if __name__ == "__main__":
    main()
