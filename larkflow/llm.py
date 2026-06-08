"""LLM client abstraction + offline MockLLM + optional DeepSeek adapter.

The whole harness depends only on `LLMClient.complete()`. Swap MockLLM (offline,
deterministic — used by demos & tests) for DeepSeekLLM (real) without touching the loop.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class LLMResponse:
    text: str = ""
    tool_call: Optional[dict] = None  # {"name": str, "args": dict}
    raw: Any = None


class LLMClient:
    def complete(self, messages: list[dict], tools: Optional[list[dict]] = None) -> LLMResponse:
        raise NotImplementedError


Policy = Callable[[list[dict], Optional[list[dict]]], LLMResponse]


class MockLLM(LLMClient):
    """Deterministic, offline LLM. Drive it with a `policy(messages, tools) -> LLMResponse`.

    With no policy it returns a trivial echo — enough to keep the loop turning in tests.
    """

    def __init__(self, policy: Optional[Policy] = None) -> None:
        self.policy = policy
        self.calls = 0

    def complete(self, messages: list[dict], tools: Optional[list[dict]] = None) -> LLMResponse:
        self.calls += 1
        if self.policy is not None:
            return self.policy(messages, tools)
        last = messages[-1]["content"] if messages else ""
        return LLMResponse(text=f"[mock] {str(last)[:80]}")


class DeepSeekLLM(LLMClient):
    """Optional real adapter (OpenAI-compatible Chat Completions). Needs DEEPSEEK_API_KEY.

    Intentionally thin — the harness runs fully offline with MockLLM; this is just proof
    the same interface drives a production model.
    """

    def __init__(self, model: str = "deepseek-chat", base_url: str = "https://api.deepseek.com/v1") -> None:
        self.model = model
        self.base_url = base_url
        self.key = os.getenv("DEEPSEEK_API_KEY")

    def complete(self, messages: list[dict], tools: Optional[list[dict]] = None) -> LLMResponse:
        if not self.key:
            raise RuntimeError("DEEPSEEK_API_KEY not set — use MockLLM for offline runs")
        import requests  # lazy import; only needed for real calls

        payload: dict = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json=payload,
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        tool_call = None
        if msg.get("tool_calls"):
            fn = msg["tool_calls"][0]["function"]
            tool_call = {"name": fn["name"], "args": json.loads(fn.get("arguments") or "{}")}
        return LLMResponse(text=msg.get("content") or "", tool_call=tool_call, raw=data)
