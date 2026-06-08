"""Eval loop — golden set + LLM-as-Judge (the "how do you know it works" pillar).

The interview question "你怎么评估 agent 好不好" has a concrete answer here:
  • a golden set of {input, expect} cases, run through any agent callable
  • a Judge that scores each output (pass / fail + reason). KeywordJudge is deterministic (offline,
    tests); LLMJudge prompts an LLM to grade — real, and offline via MockLLM with a fixed policy.
Reports a pass-rate — the north-star you put on a dashboard, or quote in an interview.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Union


@dataclass
class Case:
    input: str
    expect: Union[str, list]      # substring(s) a correct answer must contain (the judge decides how)
    id: str = ""


@dataclass
class Verdict:
    case_id: str
    passed: bool
    reason: str
    output: str


class Judge:
    def score(self, case: Case, output: str) -> tuple[bool, str]:
        raise NotImplementedError


class KeywordJudge(Judge):
    """Deterministic offline judge: pass iff every expected substring appears (case-insensitive)."""

    def score(self, case: Case, output: str) -> tuple[bool, str]:
        exp = [case.expect] if isinstance(case.expect, str) else list(case.expect)
        out = (output or "").lower()
        missing = [e for e in exp if e.lower() not in out]
        return (not missing), ("matched" if not missing else f"missing: {missing}")


class LLMJudge(Judge):
    """LLM-as-Judge — the model grades the answer. Real; offline via MockLLM with a fixed policy.

    ⚠️ In production an LLM judge needs calibration against human labels — don't trust it blindly.
    """

    def __init__(self, llm) -> None:
        self.llm = llm

    def score(self, case: Case, output: str) -> tuple[bool, str]:
        prompt = [
            {"role": "system", "content": "You are a strict grader. Reply 'PASS' or 'FAIL' then a brief reason."},
            {"role": "user", "content": f"Question: {case.input}\nExpected: {case.expect}\nAnswer: {output}"},
        ]
        text = (self.llm.complete(prompt).text or "").strip()
        return text.upper().startswith("PASS"), text


def run_eval(agent_fn: Callable[[str], str], cases: list, judge: Judge) -> dict:
    """Run each case through agent_fn, judge the output → {pass_rate, passed, total, verdicts}."""
    verdicts = []
    for i, c in enumerate(cases):
        cid = c.id or f"case{i}"
        try:
            out = agent_fn(c.input)
        except Exception as e:                  # a crashing agent is a FAILED case, not a crashed eval
            verdicts.append(Verdict(cid, False, f"agent error: {e}", ""))
            continue
        passed, reason = judge.score(c, out)
        verdicts.append(Verdict(cid, passed, reason, str(out)))
    n = len(verdicts)
    passed = sum(v.passed for v in verdicts)
    return {"pass_rate": round(passed / n, 3) if n else 0.0, "passed": passed, "total": n, "verdicts": verdicts}
