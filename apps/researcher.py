"""Research-assistant agent (demo) — hybrid RAG via the harness loop.

Showcases: PERCEIVE→REASON→ACT→OBSERVE→VERIFY loop + retrieval-augmented generation
over a local corpus, where retrieval is *real* hybrid search:
  BM25 (sparse) ⊕ dense vectors, fused by Reciprocal Rank Fusion — see larkflow/retrieval.py.

Fully offline by default (MockLLM + HashEmbedder). Scale up without touching the loop:
  ResearchAgent(embedder=STEmbedder())   # real bge/MiniLM vectors
  loop swaps MockLLM → DeepSeekLLM        # real model
Every retrieval opens a trace span (doc ids + bm25/vec ranks), so the answer to
"how do you observe an agent?" is visible in the same Span tree as the loop.
"""
from __future__ import annotations
import json

from larkflow import MockLLM, LLMResponse, ToolRegistry, AgentLoop, Tracer
from larkflow.retrieval import HybridRetriever, Embedder

CORPUS = {
    "harness": ("The harness is the agent runtime around the model: it manages the loop, "
                "context compaction, tool dispatch, permissions and observability. Making a "
                "60-point agent is easy; the 90-point gap is the harness."),
    "compaction": ("Context compaction is a cheapest-first cascade: truncate oversized tool "
                   "results, drop old turns, and only summarize with an LLM as a last resort, "
                   "because summarizing costs an API call."),
    "rag": ("Retrieval-augmented generation retrieves relevant snippets from a corpus and feeds "
            "them to the model so answers stay grounded. Hybrid BM25 + vector search is common."),
    "memory": ("Layered agent memory separates short-term working memory from long-term episodic "
               "and semantic memory, with recall by similarity."),
    "multiagent": ("Multi-agent collaboration uses planner / executor / critic roles; a supervisor "
                   "re-plans when the critic rejects the result."),
}


class ResearchAgent:
    def __init__(self, corpus: dict | None = None, retriever: HybridRetriever | None = None,
                 embedder: Embedder | None = None, tracer: Tracer | None = None) -> None:
        self.corpus = corpus or CORPUS
        self.tracer = tracer or Tracer()
        self.retriever = retriever or HybridRetriever(self.corpus, embedder=embedder)
        self.tools = ToolRegistry()
        self.tools.add(
            "search_docs", self._search,
            "Hybrid (BM25 + vector, RRF-fused) retrieval of top-k snippets for a query.",
            {"type": "object",
             "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
             "required": ["query"]},
        )

    def _search(self, query: str, k: int = 3) -> list[str]:
        with self.tracer.span("retrieve.hybrid", query=query, k=k) as sp:
            hits = self.retriever.search(query, k=k, return_hits=True)
            sp.attrs["n_hits"] = len(hits)
            sp.attrs["hits"] = [
                {"doc": h.doc_id, "rrf": h.score, "bm25_rank": h.bm25_rank, "vec_rank": h.vec_rank}
                for h in hits
            ]
        # Return bounded excerpts, not full chunks: the harness caps tool results (loop ~1000 chars,
        # compaction layer-1 at 800), so k×240 stays under budget and survives intact for the policy
        # to parse. Excerpts are also the right granularity for grounding an answer.
        return [h.text[:240] for h in hits]

    def _policy(self, messages, tools):
        has_tool = any(m["role"] == "tool" for m in messages)
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        if not has_tool:
            return LLMResponse(tool_call={"name": "search_docs", "args": {"query": user, "k": 3}})
        tool_msg = [m["content"] for m in messages if m["role"] == "tool"][-1]
        try:
            parsed = json.loads(tool_msg)
            if not parsed.get("ok", True):       # the tool itself errored — surface it, don't mask as "no results"
                return LLMResponse(text=f"FAIL: retrieval error — {parsed.get('error', 'unknown')}")
            snippets = parsed.get("value", [])
        except json.JSONDecodeError:
            # harness truncated an oversized tool result mid-JSON. Recover the readable snippet
            # prefixes via regex rather than echoing raw JSON internals back to the user.
            import re
            snippets = re.findall(r'"([^"]{20,})"', tool_msg) or None
        if snippets is None:
            return LLMResponse(text="基于检索到的上下文作答（结果较长，已被 harness 压缩截断，仅取可读前缀）。")
        if not snippets:
            return LLMResponse(text="FAIL: no relevant documents found.")
        answer = f"基于检索到的 {len(snippets)} 条片段作答： " + " ".join(s[:120] for s in snippets)
        return LLMResponse(text=answer)

    def run(self, question: str) -> dict:
        loop = AgentLoop(MockLLM(self._policy), self.tools, tracer=self.tracer, max_iters=4)
        return loop.run(question)
