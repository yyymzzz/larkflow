"""Corpus ingestion — turn real files (.md / .txt / .pdf) into a {doc_id: text} corpus.

Makes the "接 arXiv / 大创 PDF 语料" step real instead of aspirational: point `load_corpus`
at a file or a folder and get a dict ready for `HybridRetriever(corpus)`.

  • .md / .txt   — stdlib, always available
  • .pdf         — lazy optional parser, first of PyMuPDF → pdfplumber → pypdf that is installed
  • chunk_chars  — split long docs into ~N-char pieces so retrieval granularity stays useful
"""
from __future__ import annotations
import os
from typing import Optional


def _pdf_parser() -> Optional[str]:
    """Name of the first installed PDF parser, or None — lets load_corpus fail fast & clearly."""
    import importlib.util
    for mod in ("fitz", "pdfplumber", "pypdf"):
        if importlib.util.find_spec(mod):
            return mod
    return None


def _read_pdf(path: str) -> str:
    """Extract text from a PDF using whichever parser is installed (all optional/lazy)."""
    try:
        import fitz  # PyMuPDF
        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except ImportError:
        pass
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(path).pages)
    except ImportError as e:
        raise RuntimeError(
            "No PDF parser installed — `pip install pymupdf` (or pdfplumber / pypdf) to ingest PDFs."
        ) from e


def load_corpus(path: str, *, exts=(".md", ".txt", ".pdf"),
                chunk_chars: Optional[int] = None) -> dict:
    """Load a file or a directory tree into `{doc_id: text}`.

    doc_id is the path relative to `path` (file basename for a single file), suffixed `#i` when chunked.
    Empty / unreadable docs are skipped. Non-matching extensions are ignored.
    """
    if os.path.isdir(path):
        files = [os.path.join(r, n) for r, _, names in os.walk(path) for n in names
                 if os.path.splitext(n)[1].lower() in exts]
        base = path
    elif os.path.isfile(path):
        files = [path]
        base = os.path.dirname(path) or "."
    else:
        raise FileNotFoundError(path)

    # fail fast on a real setup error (PDFs requested but no parser) vs silently skipping every PDF
    if any(f.lower().endswith(".pdf") for f in files) and _pdf_parser() is None:
        raise RuntimeError("PDF files found but no parser installed — `pip install pymupdf` (or pdfplumber / pypdf).")

    corpus: dict = {}
    for fp in sorted(files):
        ext = os.path.splitext(fp)[1].lower()
        try:
            if ext == ".pdf":
                text = _read_pdf(fp)
            else:
                with open(fp, encoding="utf-8", errors="replace") as f:
                    text = f.read()
        except Exception:
            continue  # skip one unreadable file (corrupt / encrypted PDF, …) — "unreadable docs are skipped"
        text = text.strip()
        if not text:
            continue
        rel = os.path.relpath(fp, base).replace("\\", "/")
        if chunk_chars and len(text) > chunk_chars:
            for i, start in enumerate(range(0, len(text), chunk_chars)):
                corpus[f"{rel}#{i}"] = text[start:start + chunk_chars]
        else:
            corpus[rel] = text
    return corpus
