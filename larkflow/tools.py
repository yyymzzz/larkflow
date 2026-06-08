"""Tool registry + function-calling — 工具调用 / function calling.

Tools expose an OpenAI-style `spec()` for the LLM. `call()` dispatches a tool_call,
wrapping execution in a trace span and `guarded()` so a failing tool returns a result
dict (never raises into the loop).
"""
from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable

from .resilience import guarded


def _span(tracer, span_name: str, **attrs):
    return tracer.span(span_name, **attrs) if tracer else nullcontext()


@dataclass
class Tool:
    name: str
    fn: Callable
    description: str = ""
    schema: dict = field(default_factory=dict)

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema or {"type": "object", "properties": {}},
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def add(self, name: str, fn: Callable, description: str = "", schema: dict | None = None) -> Tool:
        return self.register(Tool(name, fn, description, schema or {}))

    def tool(self, name: str, description: str = "", schema: dict | None = None):
        def deco(fn: Callable) -> Callable:
            self.register(Tool(name, fn, description, schema or {}))
            return fn
        return deco

    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, args: dict | None, tracer=None) -> dict:
        if name not in self._tools:
            if tracer:
                tracer.event("tool.unknown", name=name)
            return {"ok": False, "error": f"unknown tool: {name}"}
        tool = self._tools[name]
        with _span(tracer, "tool", tool=name):
            return guarded(lambda: tool.fn(**(args or {})), tracer=tracer)
