"""Chunking and a dependency-free demo retriever.

The demo retriever exists so `pilotcheck demo` and the tests can run without any
model download or API key. It combines BM25, hashed character-ngram vectors and
Reciprocal Rank Fusion, and can optionally add a lexical rerank.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .text import coverage, tokenize

CORPUS_SUFFIXES = {".md", ".markdown", ".txt"}
_HEADING_RE = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    heading: str = ""

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.chunk_id}"


def _split_at_level(text: str) -> list[tuple[str, str]]:
    """Split markdown at the most frequent heading level, keeping sub-sections."""

    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]
    counts = Counter(len(m.group(1)) for m in matches)
    split_level = max(counts, key=lambda level: (counts[level], -level))
    headings = [m for m in matches if len(m.group(1)) == split_level]
    first = matches[0]
    doc_title = first.group(2).strip() if len(first.group(1)) < split_level else ""
    prefix = f"# {doc_title}\n" if doc_title else ""
    sections: list[tuple[str, str]] = []
    for index, heading in enumerate(headings):
        start = heading.start()
        end = len(text)
        for candidate in matches:
            if candidate.start() > start and len(candidate.group(1)) <= split_level:
                end = candidate.start()
                break
        body = text[start:end].strip()
        if body:
            sections.append((re.sub(r"\s+", " ", heading.group(2)).strip(), prefix + body))
    # Text before the first split heading is kept as its own section.
    pre = text[: headings[0].start()].strip() if headings else text.strip()
    if pre and headings and headings[0].start() > 0:
        pre_body = pre
        if not re.search(r"\S", prefix):
            pre_body = doc_title if doc_title else pre
        sections.insert(0, (doc_title or "前言", pre_body)) if not doc_title else None
    return sections or [("", text.strip())]


def _windows(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")
    if len(text) <= size:
        return [text.strip()] if text.strip() else []
    result: list[str] = []
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            result.append(piece)
        if start + size >= len(text):
            break
    return result


def chunk_document(
    doc_id: str,
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    strategy: str = "heading",
) -> list[Chunk]:
    if strategy not in {"heading", "fixed"}:
        raise ValueError(f"unknown chunk strategy: {strategy!r}")
    chunks: list[Chunk] = []
    if strategy == "fixed":
        sections = [("", text)]
    else:
        sections = _split_at_level(text)
    for heading, body in sections:
        for piece in _windows(body, chunk_size, chunk_overlap):
            chunks.append(Chunk(doc_id=doc_id, chunk_id=len(chunks), text=piece, heading=heading))
    return chunks


def load_chunks(
    corpus_dir: str | Path,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    strategy: str = "heading",
) -> list[Chunk]:
    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        raise FileNotFoundError(f"corpus_dir not found: {corpus_path}")
    files = sorted(p for p in corpus_path.rglob("*") if p.suffix.lower() in CORPUS_SUFFIXES)
    if not files:
        raise ValueError(f"no .md/.txt files under {corpus_path}")
    chunks: list[Chunk] = []
    for path in files:
        doc_id = path.relative_to(corpus_path).as_posix()
        chunks.extend(
            chunk_document(
                doc_id,
                path.read_text(encoding="utf-8"),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                strategy=strategy,
            )
        )
    return chunks


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._docs: list[Counter[str]] = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self._lengths = [sum(counter.values()) for counter in self._docs]
        self._avgdl = sum(self._lengths) / max(1, len(self._lengths))
        self._df: Counter[str] = Counter()
        for counter in self._docs:
            self._df.update(counter.keys())
        n = len(chunks)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in self._df.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores: list[float] = []
        for idx, counter in enumerate(self._docs):
            length = self._lengths[idx] or 1
            score = 0.0
            for term in terms:
                tf = counter.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * length / (self._avgdl or 1))
                score += self._idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            scores.append(score)
        return scores


class HashingDenseIndex:
    """Deterministic hashed char-ngram embedding (no model download)."""

    def __init__(self, chunks: list[Chunk], dim: int = 256) -> None:
        self.chunks = chunks
        self.dim = dim
        self._vectors = [self._embed(chunk.text) for chunk in chunks]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def scores(self, query: str) -> list[float]:
        query_vec = self._embed(query)
        return [
            sum(a * b for a, b in zip(query_vec, doc_vec, strict=False))
            for doc_vec in self._vectors
        ]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def _order(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        mode: str = "hybrid",
        rerank: str = "none",
    ) -> None:
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"unknown retrieval mode: {mode!r}")
        if rerank not in {"none", "lexical"}:
            raise ValueError(f"unknown rerank mode: {rerank!r}")
        self.chunks = chunks
        self.mode = mode
        self.rerank = rerank
        self._bm25 = BM25Index(chunks)
        self._dense = HashingDenseIndex(chunks)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        if self.mode == "bm25":
            raw = self._bm25.scores(query)
            ordered = _order(raw)
            base = {idx: raw[idx] for idx in ordered}
        elif self.mode == "dense":
            raw = self._dense.scores(query)
            ordered = _order(raw)
            base = {idx: raw[idx] for idx in ordered}
        else:
            bm = self._bm25.scores(query)
            dn = self._dense.scores(query)
            base = {}
            for ordered in (_order(bm), _order(dn)):
                for rank, idx in enumerate(ordered, start=1):
                    base[idx] = base.get(idx, 0.0) + 1.0 / (60 + rank)
            ordered = sorted(base, key=lambda idx: (-base[idx], idx))
        if self.rerank == "lexical":
            ordered = sorted(
                ordered,
                key=lambda idx: (
                    round(coverage(query, self.chunks[idx].text), 3),
                    base[idx],
                ),
                reverse=True,
            )
        return [Hit(self.chunks[idx], base[idx]) for idx in ordered[: max(1, top_k)]]
