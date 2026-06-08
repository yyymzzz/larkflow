"""Layered memory — 分层记忆: working / episodic / semantic.

- working:  short-term turn buffer (bounded); overflow spills to episodic (never silently lost).
- episodic: past episodes / evicted turns (what happened).
- semantic: durable facts, recalled by keyword overlap (a primitive but real retrieval —
            also the backbone of the researcher app's RAG).
"""
from __future__ import annotations
import re
import time
from collections import deque
from dataclasses import dataclass, field


def _keywords(text: str) -> set:
    return {w.lower() for w in re.findall(r"[\w一-鿿]+", str(text)) if len(w) > 1}


@dataclass
class LayeredMemory:
    working_capacity: int = 12
    working: deque = field(default_factory=deque)
    episodic: list = field(default_factory=list)   # [{"ts", "summary", "data"}]
    semantic: dict = field(default_factory=dict)    # key -> {"text", "kw"}

    def add_working(self, role: str, content: str) -> None:
        self.working.append({"role": role, "content": content, "ts": time.time()})
        while len(self.working) > self.working_capacity:
            evicted = self.working.popleft()
            self.episodic.append(
                {"ts": evicted["ts"], "summary": str(evicted["content"])[:160], "data": evicted}
            )

    def context(self) -> list[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self.working]

    def remember_episode(self, summary: str, data=None) -> None:
        self.episodic.append({"ts": time.time(), "summary": summary, "data": data})

    def store_fact(self, key: str, text: str) -> None:
        self.semantic[key] = {"text": text, "kw": _keywords(text)}

    def recall(self, query: str, k: int = 3) -> list[str]:
        q = _keywords(query)
        scored = []
        for v in self.semantic.values():
            overlap = len(q & v["kw"])
            if overlap:
                scored.append((overlap, v["text"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:k]]
