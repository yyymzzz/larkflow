"""Run the research agent over REAL files (P1 真语料 demo).

Ingests this very project's source (`larkflow/*.py`) as the corpus, then asks the agent a
question about the harness — answered by retrieving from the modules' own docstrings. A real
multi-document corpus, fully offline. Swap `embedder=STEmbedder()` for real bge semantics, and
point `load_corpus` at your 大创 / arXiv PDFs to make it a real research assistant.

    python examples/run_researcher_on_files.py
"""
import os
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from larkflow import load_corpus, Tracer  # noqa: E402
from apps.researcher import ResearchAgent  # noqa: E402


def main() -> None:
    pkg = os.path.join(ROOT, "larkflow")
    corpus = load_corpus(pkg, exts=(".py",), chunk_chars=600)
    print(f"ingested {len(corpus)} chunks from {os.path.relpath(pkg, ROOT)}/*.py\n")

    q = "how does context compaction decide what to drop?"
    t = Tracer()
    out = ResearchAgent(corpus=corpus, tracer=t).run(q)
    print("Q:", q)
    print("A:", out["output"][:500])
    print(f"\n[success={out['success']} iters={out['iters']}]")
    print("--- which source chunks the hybrid retriever surfaced ---")
    for s in t.export():
        if s["name"] == "retrieve.hybrid":
            for h in s["attrs"].get("hits", []):
                print(f"   {h['doc']:24s} rrf={h['rrf']}  bm25#{h['bm25_rank']}  vec#{h['vec_rank']}")


if __name__ == "__main__":
    main()
