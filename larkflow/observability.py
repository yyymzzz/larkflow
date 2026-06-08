"""Structured tracing (Langfuse-style spans) — the 可观测性 pillar.

Every phase / tool / agent call opens a span. Spans nest into a tree and export
to JSONL, so you can answer the interview question "how do you observe an agent?"
with: Span / Trace / Session, duration + status per node, north-star = task success.
"""
from __future__ import annotations
import json
import time
import threading
import itertools
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

_counter = itertools.count(1)


@dataclass
class Span:
    id: int
    name: str
    parent: Optional[int]
    start: float
    end: Optional[float] = None
    status: str = "ok"
    attrs: dict = field(default_factory=dict)

    @property
    def duration_ms(self) -> Optional[float]:
        return None if self.end is None else round((self.end - self.start) * 1000, 2)


class Tracer:
    """Collects spans into a tree; export to JSONL / pretty summary."""

    def __init__(self) -> None:
        self._spans: list[Span] = []
        self._stack: list[int] = []
        self._lock = threading.Lock()

    @contextmanager
    def span(self, name: str, **attrs: Any):
        with self._lock:
            sid = next(_counter)
            parent = self._stack[-1] if self._stack else None
            sp = Span(id=sid, name=name, parent=parent, start=time.time(), attrs=dict(attrs))
            self._spans.append(sp)
            self._stack.append(sid)
        try:
            yield sp
        except Exception as e:  # record + re-raise (the loop decides whether to contain it)
            sp.status = f"error:{type(e).__name__}"
            sp.attrs["error"] = str(e)
            raise
        finally:
            sp.end = time.time()
            with self._lock:
                if self._stack and self._stack[-1] == sid:
                    self._stack.pop()

    def event(self, name: str, **attrs: Any) -> None:
        with self._lock:
            sid = next(_counter)
            parent = self._stack[-1] if self._stack else None
            now = time.time()
            self._spans.append(Span(id=sid, name=name, parent=parent, start=now, end=now, attrs=dict(attrs)))

    def export(self) -> list[dict]:
        out = []
        for s in self._spans:
            d = asdict(s)
            d["duration_ms"] = s.duration_ms
            out.append(d)
        return out

    def to_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for s in self.export():
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    def summary(self) -> str:
        by_id = {s.id: s for s in self._spans}

        def depth(s: Span) -> int:
            d, p = 0, s.parent
            while p is not None:
                d += 1
                p = by_id[p].parent
            return d

        lines = []
        for s in self._spans:
            dur = "" if s.duration_ms is None else f" {s.duration_ms}ms"
            tag = "" if s.status == "ok" else f" !{s.status}"
            lines.append("  " * depth(s) + f"• {s.name}{dur}{tag}")
        return "\n".join(lines)

    @property
    def task_success_rate(self) -> float:
        """North-star metric: fraction of VERIFY spans that passed."""
        verifies = [s for s in self._spans if s.name.endswith("VERIFY")]
        if not verifies:
            return 0.0
        ok = sum(1 for s in verifies if s.attrs.get("passed"))
        return round(ok / len(verifies), 3)

    def to_langfuse(self, trace_name: str = "larkflow", **kw: Any) -> str:
        """Replay this trace into Langfuse (optional, real). Offline runs ignore this entirely."""
        return LangfuseExporter(**kw).export(self, trace_name=trace_name)


def _topo_order(spans: list) -> list:
    """Order spans so each parent precedes its children — robust to an out-of-order input list
    (concurrent threads can close spans out of creation order). No cycles are possible: a span's
    parent is always an already-open span from the moment it was created."""
    by_id = {s.id: s for s in spans}
    ordered: list = []
    seen: set = set()

    def emit(s) -> None:
        if s.id in seen:
            return
        parent = by_id.get(s.parent)
        if parent is not None:
            emit(parent)
        seen.add(s.id)
        ordered.append(s)

    for s in spans:
        emit(s)
    return ordered


class LangfuseExporter:
    """Optional *real* Langfuse sink for a Tracer's span tree — the production twin of the
    offline export, exactly as DeepSeekLLM is to MockLLM. The offline Tracer needs no keys
    and never imports langfuse; this is only constructed when you opt into real observability.

    Needs LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY (+ optional LANGFUSE_HOST) and `pip install langfuse`.
    """

    def __init__(self, public_key: Optional[str] = None, secret_key: Optional[str] = None,
                 host: Optional[str] = None) -> None:
        import os
        self.public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
        self.host = host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        if not (self.public_key and self.secret_key):
            raise RuntimeError(
                "LangfuseExporter needs LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY "
                "(the offline Tracer works without any keys)."
            )
        try:
            from langfuse import Langfuse  # lazy, optional dependency
        except ImportError as e:
            raise RuntimeError("Langfuse not installed — run `pip install langfuse`.") from e
        self._client = Langfuse(public_key=self.public_key, secret_key=self.secret_key, host=self.host)

    def export(self, tracer: "Tracer", trace_name: str = "larkflow") -> str:
        """Stream a finished Tracer's spans into one Langfuse trace, preserving the parent tree.

        Robust to an out-of-order `_spans` list (e.g. spans closed by concurrent threads): we emit
        in **topological order** so a parent Langfuse node always exists before its children attach.
        """
        from datetime import datetime, timezone

        def _ts(t: Optional[float]):
            return datetime.fromtimestamp(t, tz=timezone.utc) if t else None

        trace = self._client.trace(name=trace_name,
                                   metadata={"task_success_rate": tracer.task_success_rate})
        nodes: dict = {}
        for s in _topo_order(tracer._spans):   # parent precedes child, even if _spans is out of order
            parent = nodes.get(s.parent, trace)
            nodes[s.id] = parent.span(
                name=s.name, start_time=_ts(s.start), end_time=_ts(s.end),
                level="DEFAULT" if s.status == "ok" else "ERROR",
                status_message=None if s.status == "ok" else s.status,
                metadata=s.attrs,
            )
        self._client.flush()
        return getattr(trace, "id", trace_name)
