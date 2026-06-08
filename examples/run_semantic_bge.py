"""Semantic upgrade demo — HashEmbedder (offline) vs real bge STEmbedder, same corpus & query.

Shows WHY real embeddings matter: hash vectors are non-semantic noise that RRF dilutes, so a
lexically-perfect hit can get dragged down; bge ranks the genuinely-relevant module to the top.
Needs `sentence-transformers` + a one-time bge model download (cached afterwards).

    python examples/run_semantic_bge.py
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

from larkflow import load_corpus, HybridRetriever, HashEmbedder, STEmbedder  # noqa: E402


def show(label: str, retr: HybridRetriever, query: str) -> None:
    print(f"\n[{label}]")
    for h in retr.search(query, k=5, return_hits=True):
        print(f"   {h.doc_id:24s} rrf={h.score:.5f}  bm25#{h.bm25_rank}  vec#{h.vec_rank}")


def main() -> None:
    corpus = load_corpus(os.path.join(ROOT, "larkflow"), exts=(".py",), chunk_chars=600)
    q = "how does context compaction decide what to drop?"
    print(f"corpus: {len(corpus)} chunks from larkflow/*.py")
    print(f"query : {q!r}")

    show("HashEmbedder (offline, non-semantic)", HybridRetriever(corpus, embedder=HashEmbedder()), q)
    print("\nloading bge-small (cached after first run)...")
    show("STEmbedder bge-small (real semantic)", HybridRetriever(corpus, embedder=STEmbedder()), q)
    print("\n→ bge lifts compaction.py via real semantic similarity; the hash vector cannot.")


if __name__ == "__main__":
    main()
