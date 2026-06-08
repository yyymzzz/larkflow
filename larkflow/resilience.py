"""Fault tolerance — 容错机制.

The harness's iron rule (straight from real agent interviews): a single tool failure
must NEVER abort the main loop. Wrap tool calls with `guarded()` so failures come back
as a result dict the model can react to. Plus retry-with-backoff and a circuit breaker.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable


class ToolError(Exception):
    ...


def retry(fn: Callable, attempts: int = 2, base_delay: float = 0.0, tracer=None):
    """Call fn up to attempts+1 times. Re-raises the last error if all fail."""
    last: Exception | None = None
    for i in range(attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — intentional broad retry boundary
            last = e
            if tracer:
                tracer.event("retry", attempt=i + 1, error=str(e))
            if i < attempts and base_delay:
                time.sleep(base_delay * (2 ** i))
    assert last is not None
    raise last


@dataclass
class CircuitBreaker:
    threshold: int = 3
    fails: int = 0
    open: bool = False

    def record(self, ok: bool) -> None:
        if ok:
            self.fails, self.open = 0, False
        else:
            self.fails += 1
            if self.fails >= self.threshold:
                self.open = True

    def allow(self) -> bool:
        return not self.open


def guarded(fn: Callable, tracer=None) -> dict:
    """Run a tool and CONTAIN failure: return a result dict instead of raising.

    {"ok": True, "value": ...}  or  {"ok": False, "error": "..."}
    This is what keeps the loop alive when a tool blows up.
    """
    try:
        return {"ok": True, "value": fn()}
    except Exception as e:  # noqa: BLE001
        if tracer:
            tracer.event("tool_failure_contained", error=f"{type(e).__name__}: {e}")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
