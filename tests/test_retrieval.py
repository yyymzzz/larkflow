"""Offline tests for hybrid retrieval (BM25 + dense vectors + RRF) and the Langfuse guard.

Everything here runs with zero network and zero model download: BM25 and RRF are real
algorithms; the dense side uses HashEmbedder (deterministic). STEmbedder / Langfuse are the
production swaps and are intentionally NOT exercised here (they'd need weights / keys).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from larkflow import LangfuseExporter  # noqa: E402
from larkflow.retrieval import (  # noqa: E402
    BM25Okapi, HashEmbedder, VectorIndex, HybridRetriever, tokenize,
)

DOCS = {
    "harness": "The harness is the agent runtime: loop, tool dispatch, permissions, observability.",
    "rag": ("Retrieval augmented generation retrieves snippets from a corpus to ground answers; "
            "hybrid BM25 plus vector search is common."),
    "memory": "Layered memory separates working memory from episodic and semantic memory.",
    "editing": "ffmpeg cuts video clips into a timeline for an auto editing agent.",
}
TEXTS = list(DOCS.values())  # harness=0, rag=1, memory=2, editing=3


def test_bm25_ranks_lexical_match_first():
    bm = BM25Okapi([tokenize(t) for t in TEXTS])
    scores = bm.scores(tokenize("video editing ffmpeg"))
    assert scores[3] == max(scores) and scores[3] > 0      # the editing doc wins on lexical overlap


def test_vector_index_offline_cosine():
    vi = VectorIndex(HashEmbedder()).build(TEXTS)
    s = vi.scores("episodic semantic working memory")
    assert len(s) == 4
    assert s.index(max(s)) == 2                            # the memory doc is most similar


def test_hybrid_fuses_both_rankers():
    hits = HybridRetriever(DOCS).search("retrieval augmented generation", k=3, return_hits=True)
    assert hits[0].doc_id == "rag"
    # the winner was surfaced by BOTH the sparse and dense rankers — the whole point of hybrid
    assert hits[0].bm25_rank is not None and hits[0].vec_rank is not None
    assert hits[0].score > 0


def test_hybrid_no_signal_returns_empty():
    # vec_floor > 1.0 makes the dense path mathematically unable to contribute (cosine ≤ 1.0),
    # so retrieval is lexical-only; a term present in NO document must return an honest empty result.
    # (Deterministic — does not rely on hash-noise staying below an arbitrary floor.)
    assert HybridRetriever(DOCS).search("xylophonexyz", k=3, vec_floor=1.01) == []


def test_load_corpus_ingests_and_drives_retriever(tmp_path):
    # real files (.md/.txt) → corpus → retriever, end to end; binaries ignored, long docs chunked
    from larkflow.corpus import load_corpus
    from larkflow.retrieval import HybridRetriever
    (tmp_path / "rag.md").write_text(
        "# RAG\nRetrieval augmented generation grounds answers in a corpus.", encoding="utf-8")
    (tmp_path / "long.txt").write_text("alpha " * 60, encoding="utf-8")     # ~360 chars
    (tmp_path / "skip.png").write_bytes(b"\x89PNG\r\n")
    corpus = load_corpus(str(tmp_path), chunk_chars=120)
    assert any(k.endswith("rag.md") for k in corpus)                       # short md kept whole
    assert sum(1 for k in corpus if "long.txt" in k) >= 2                  # long txt chunked
    assert all("skip.png" not in k for k in corpus)                       # binary ignored
    hits = HybridRetriever(corpus).search("retrieval augmented generation", k=2, return_hits=True)
    assert hits and hits[0].doc_id.endswith("rag.md")


def test_researcher_survives_large_tool_results():
    # regression (real-corpus bug): large retrieved chunks get truncated by the harness tool-result
    # budget; the agent must still answer (bounded excerpts + graceful parse), not false-FAIL.
    from apps.researcher import ResearchAgent
    big = {f"doc{i}": ("compaction truncates oversized tool results then drops old turns. " * 12)
           for i in range(4)}
    out = ResearchAgent(corpus=big).run("how does compaction work")
    assert out["success"]                       # must NOT be a false "no relevant documents"
    assert "compaction" in out["output"].lower()


def test_topo_order_parents_before_children():
    # Fix C regression guard: even when _spans is OUT OF ORDER (child listed before parent),
    # _topo_order must emit every parent before its children so Langfuse nesting stays correct.
    from larkflow.observability import Span, _topo_order
    child = Span(id=2, name="child", parent=1, start=0.0, end=1.0)
    root = Span(id=1, name="root", parent=None, start=0.0, end=2.0)
    grand = Span(id=3, name="grandchild", parent=2, start=0.0, end=0.5)
    ordered = _topo_order([child, grand, root])          # intentionally scrambled input
    pos = {s.id: i for i, s in enumerate(ordered)}
    assert pos[1] < pos[2] < pos[3]                      # root → child → grandchild
    assert len(ordered) == 3


def test_langfuse_exporter_requires_keys(monkeypatch):
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError):
        LangfuseExporter()                                # offline default must not silently no-op
