"""LarkFlow — a lightweight agentic harness.

The "harness layer" the AI-agent job market keeps asking about, in ~700 lines:
PERCEIVE→REASON→ACT→OBSERVE→VERIFY loop, multi-agent (planner/executor/critic),
layered memory, sandboxed tools, fault-tolerant retries, context compaction,
hybrid BM25+vector retrieval (RRF), and structured trace observability.

Runs fully OFFLINE with MockLLM + HashEmbedder (no API key, no model download).
Plug DeepSeekLLM / STEmbedder / LangfuseExporter for real models, embeddings and tracing.
"""
from .observability import Tracer, Span, LangfuseExporter
from .llm import LLMClient, MockLLM, DeepSeekLLM, LLMResponse
from .memory import LayeredMemory
from .compaction import compact, est_tokens
from .resilience import retry, CircuitBreaker, guarded, ToolError
from .sandbox import Sandbox, SandboxError
from .tools import Tool, ToolRegistry
from .agents import Planner, Executor, Critic, Supervisor
from .loop import AgentLoop
from .retrieval import (
    HybridRetriever, BM25Okapi, VectorIndex, HashEmbedder, STEmbedder, Embedder, Hit, tokenize,
)
from .corpus import load_corpus
from .mcp import MCPServer, MCPClient, inprocess_transport, mcp_registry, MCPError
from .eval import Case, Verdict, Judge, KeywordJudge, LLMJudge, run_eval

__version__ = "0.2.0"
__all__ = [
    "Tracer", "Span", "LangfuseExporter",
    "LLMClient", "MockLLM", "DeepSeekLLM", "LLMResponse",
    "LayeredMemory", "compact", "est_tokens", "retry", "CircuitBreaker",
    "guarded", "ToolError", "Sandbox", "SandboxError", "Tool", "ToolRegistry",
    "Planner", "Executor", "Critic", "Supervisor", "AgentLoop",
    "HybridRetriever", "BM25Okapi", "VectorIndex", "HashEmbedder", "STEmbedder",
    "Embedder", "Hit", "tokenize", "load_corpus",
    "MCPServer", "MCPClient", "inprocess_transport", "mcp_registry", "MCPError",
    "Case", "Verdict", "Judge", "KeywordJudge", "LLMJudge", "run_eval",
]
