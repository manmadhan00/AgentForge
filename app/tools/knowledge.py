"""Retrieval-Augmented Generation store: BM25 ranking over chunked documents (no external services)."""
from __future__ import annotations

import math
import re
import threading
from collections import Counter
from pathlib import Path

from ..config import DOCS
from .registry import tool

_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("a an the and or of to in on for is are was were be by with as at from that this it its into your you our we".split())


def tokens(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in _STOP and len(t) > 1]


def read_file(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="ignore")


def chunk(text: str, size: int = 90, overlap: int = 25) -> list[str]:
    words = text.split()
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        i += size - overlap
    return [c for c in out if c.strip()]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lock = threading.Lock()
        self.chunks: list[dict] = []
        self.df: Counter = Counter()
        self.avgdl = 1.0

    def build(self, folder: Path = DOCS) -> int:
        chunks = []
        for p in sorted(folder.glob("*")):
            if p.suffix.lower() in {".md", ".txt", ".pdf"}:
                for i, c in enumerate(chunk(read_file(p))):
                    chunks.append({"source": p.name, "part": i + 1, "text": c, "tf": Counter(tokens(c))})
        df = Counter()
        for c in chunks:
            df.update(c["tf"].keys())
        with self.lock:
            self.chunks, self.df = chunks, df
            self.avgdl = sum(sum(c["tf"].values()) for c in chunks) / max(len(chunks), 1)
        return len(chunks)

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = tokens(query)
        n = len(self.chunks)
        scored = []
        for c in self.chunks:
            dl = sum(c["tf"].values()) or 1
            s = 0.0
            for t in q:
                f = c["tf"].get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [{"score": round(s, 3), "source": c["source"], "part": c["part"], "text": c["text"]} for s, c in scored[:k]]


INDEX = BM25Index()
INDEX.build()


@tool("search_docs", "Search the company knowledge base (uploaded documents). Returns the best passages with their source.",
      {"query": "string"})
def search_docs(query: str) -> str:
    hits = INDEX.search(query)
    if not hits:
        return "No matching passages in the knowledge base."
    return "\n\n".join(f"[{h['source']} #{h['part']}] {h['text']}" for h in hits)
