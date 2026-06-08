"""Hybrid retrieval — BM25 + dense vectors fused with Reciprocal Rank Fusion (RRF).

The 检索 pillar behind the research-assistant app. Three *real* algorithms, all
runnable offline (no API, no model download in the default path):

  • BM25Okapi      — classic sparse lexical ranking, pure-stdlib (no rank_bm25 dep)
  • VectorIndex    — dense cosine top-k over embeddings (numpy brute-force; FAISS-swappable)
  • HybridRetriever — RRF fuses the two rankings; rank-based, so it ignores the
                      incompatible score scales of BM25 (unbounded) vs cosine ([-1, 1])

Embeddings degrade gracefully, exactly like llm.py's MockLLM ↔ DeepSeekLLM split:

  • HashEmbedder — deterministic hashing-trick vectors; offline, stable across runs,
                   no model download → used by demos & tests (keeps the suite offline)
  • STEmbedder   — real sentence-transformers (e.g. BAAI/bge-small); lazy import,
                   the production twin you swap in to scale up

Interview line: "retrieval is hybrid BM25 + dense, fused by RRF — I fuse on *rank*
not score because BM25 and cosine live on different scales; a doc surfaced by *both*
rankers wins, which is the whole point of hybrid."
"""
from __future__ import annotations
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# latin words OR single CJK chars (CJK is segmented one char per token — cheap & language-agnostic)
_TOKEN = re.compile(r"[a-z0-9]+|[一-鿿]")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# ───────────────────────── sparse: BM25 (Okapi) ─────────────────────────
class BM25Okapi:
    """Okapi BM25, from scratch. idf uses +1 smoothing so every term stays non-negative."""

    def __init__(self, corpus_tokens: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.N = len(corpus_tokens)
        self.doc_len = [len(d) for d in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf = [Counter(d) for d in corpus_tokens]
        df: Counter = Counter()
        for d in corpus_tokens:
            for w in set(d):
                df[w] += 1
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query_tokens: Sequence[str]) -> list[float]:
        out = [0.0] * self.N
        for i in range(self.N):
            tf = self.tf[i]
            dl_norm = (1 - self.b + self.b * self.doc_len[i] / self.avgdl) if self.avgdl else 1.0
            s = 0.0
            for w in query_tokens:
                f = tf.get(w, 0)
                if not f:
                    continue
                s += self.idf.get(w, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * dl_norm)
            out[i] = s
        return out


# ───────────────────────── dense: embedders + index ─────────────────────────
class Embedder:
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # -> (n, dim), L2-normalized
        raise NotImplementedError


class HashEmbedder(Embedder):
    """Deterministic hashing-trick embeddings — offline, no model, identical every run.

    Not semantic like a trained model, but it produces genuine cosine geometry (shared
    tokens → higher similarity), which is all the demo/tests need. Swap STEmbedder for meaning.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        for w in tokenize(text):
            h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0   # signed hashing trick
        n = np.linalg.norm(v)
        # empty / no-token text → zero vector → contributes nothing to dense ranking. This is a
        # known, intended degradation: a document must be non-empty to be semantically retrievable.
        return v / n if n else v

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim))
        return np.vstack([self._vec(t) for t in texts])


class STEmbedder(Embedder):
    """Real sentence-transformers embedder (default BAAI/bge-small-en-v1.5). Lazy import.

    Proves the same VectorIndex interface drives a production model — DeepSeekLLM's role,
    one layer down. Needs `pip install sentence-transformers`; first call downloads weights.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # lazy: offline path never imports it
        self.model = SentenceTransformer(model_name)
        # the dim accessor was renamed across sentence-transformers versions — support both
        _getdim = (getattr(self.model, "get_embedding_dimension", None)
                   or self.model.get_sentence_embedding_dimension)
        self.dim = _getdim()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim))
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float64)


class VectorIndex:
    """Brute-force cosine top-k. Tiny corpora don't need FAISS; the interface is FAISS-shaped
    (build once, score many) so swapping in `faiss.IndexFlatIP` is a one-liner when you scale."""

    def __init__(self, embedder: Optional[Embedder] = None) -> None:
        self.embedder = embedder or HashEmbedder()
        self._emb: Optional[np.ndarray] = None
        self._n = 0

    def build(self, texts: Sequence[str]) -> "VectorIndex":
        self._emb = self.embedder.encode(texts)
        self._n = len(texts)
        return self

    def scores(self, query: str) -> list[float]:
        if self._emb is None or self._n == 0:
            return []
        q = self.embedder.encode([query])[0]
        return (self._emb @ q).tolist()   # both sides L2-normalized → dot == cosine


# ───────────────────────── fusion: RRF hybrid ─────────────────────────
@dataclass
class Hit:
    idx: int
    doc_id: str
    text: str
    score: float                       # fused RRF score
    bm25_rank: Optional[int] = None    # this doc's rank in the lexical ranker (None = not surfaced)
    vec_rank: Optional[int] = None     # this doc's rank in the dense ranker


class HybridRetriever:
    """BM25 ⊕ dense, fused by Reciprocal Rank Fusion: score = Σ 1 / (k + rank_r).

    A doc only earns a ranker's contribution if that ranker gave it positive signal,
    so a query with no lexical *and* no semantic hit returns [] (lets the agent honestly
    say "no relevant documents") rather than dredging up noise.
    """

    def __init__(self, docs: dict[str, str], embedder: Optional[Embedder] = None, rrf_k: int = 60) -> None:
        self.ids = list(docs.keys())
        self.texts = [docs[i] for i in self.ids]
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.vindex = VectorIndex(embedder).build(self.texts)

    def search(self, query: str, k: int = 3, *, vec_floor: float = 0.05, return_hits: bool = False):
        """Return up to `k` results, best-first. Fewer than `k` — or `[]` — when few/no docs carry
        lexical or above-floor semantic signal; **callers must handle an empty result**. With
        `return_hits=True` you get `list[Hit]` (ranks + fused score); else `list[str]` of texts.
        """
        n = len(self.texts)
        bm = self.bm25.scores(tokenize(query))
        vec = self.vindex.scores(query)

        bm_pos = [i for i in range(n) if bm[i] > 0.0]
        vec_pos = [i for i in range(n) if vec and vec[i] > vec_floor]
        cand = sorted(set(bm_pos) | set(vec_pos))
        if not cand:                       # no lexical AND no above-floor semantic signal
            return []                      # honest empty ([] is valid for either return_hits mode)

        bm_rank = {idx: r + 1 for r, idx in enumerate(sorted(bm_pos, key=lambda i: (-bm[i], i)))}
        vec_rank = {idx: r + 1 for r, idx in enumerate(sorted(vec_pos, key=lambda i: (-vec[i], i)))}

        fused = {}
        for i in cand:
            s = 0.0
            if i in bm_rank:
                s += 1.0 / (self.rrf_k + bm_rank[i])
            if i in vec_rank:
                s += 1.0 / (self.rrf_k + vec_rank[i])
            fused[i] = s

        order = sorted(cand, key=lambda i: (-fused[i], i))[:k]
        hits = [
            Hit(idx=i, doc_id=self.ids[i], text=self.texts[i], score=round(fused[i], 6),
                bm25_rank=bm_rank.get(i), vec_rank=vec_rank.get(i))
            for i in order
        ]
        return hits if return_hits else [h.text for h in hits]
