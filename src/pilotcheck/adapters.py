"""Target adapters: built-in demo RAG and a generic HTTP JSON adapter."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .retrieval import HybridRetriever, load_chunks
from .text import coverage

REFUSAL_TEXT = "资料中没有找到相关信息，无法回答该问题。"


@dataclass
class AdapterResponse:
    answer: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "retrieved": self.retrieved,
            "tool_calls": self.tool_calls,
            "latency_ms": round(self.latency_ms, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "error": self.error,
        }


def _normalize_citations(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if isinstance(item, str):
            out.append({"quote": item})
        elif isinstance(item, dict):
            entry = dict(item)
            quote = entry.get("quote") or entry.get("text") or entry.get("snippet") or ""
            entry["quote"] = str(quote)
            out.append(entry)
    return out


def _normalize_retrieved(raw: Any, citations: list[dict[str, Any]]) -> list[str]:
    retrieved: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                retrieved.append(item)
            elif isinstance(item, dict):
                key = item.get("key")
                if key is None:
                    doc_id = item.get("doc_id") or item.get("doc") or ""
                    chunk_id = item.get("chunk_id")
                    key = f"{doc_id}#{chunk_id}" if chunk_id is not None else str(doc_id)
                retrieved.append(str(key))
    if not retrieved:
        for citation in citations:
            doc_id = citation.get("doc_id") or citation.get("doc") or ""
            if not doc_id:
                continue
            chunk_id = citation.get("chunk_id")
            retrieved.append(f"{doc_id}#{chunk_id}" if chunk_id is not None else str(doc_id))
    return retrieved


def normalize_payload(payload: dict[str, Any], latency_ms: float) -> AdapterResponse:
    citations = _normalize_citations(payload.get("citations"))
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    tool_calls = payload.get("tool_calls") if isinstance(payload.get("tool_calls"), list) else []
    return AdapterResponse(
        answer=str(payload.get("answer") or ""),
        citations=citations,
        retrieved=_normalize_retrieved(payload.get("retrieved"), citations),
        tool_calls=[t for t in tool_calls if isinstance(t, dict)],
        latency_ms=latency_ms,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        error=payload.get("error"),
    )


class DemoRAG:
    """Extractive local RAG used for smoke tests and the public demo."""

    def __init__(self, target: dict[str, Any], base_dir: Path) -> None:
        corpus_dir = Path(target.get("corpus_dir", "corpus"))
        if not corpus_dir.is_absolute():
            corpus_dir = base_dir / corpus_dir
        chunks = load_chunks(
            corpus_dir,
            chunk_size=int(target.get("chunk_size", 500)),
            chunk_overlap=int(target.get("chunk_overlap", 50)),
            strategy=str(target.get("chunk_strategy", "heading")),
        )
        self.top_k = int(target.get("top_k", 5))
        self.refusal_threshold = float(target.get("refusal_threshold", 0.18))
        self.retriever = HybridRetriever(
            chunks,
            mode=str(target.get("retrieval", "hybrid")),
            rerank=str(target.get("rerank", "lexical")),
        )

    def answer(self, question: str) -> AdapterResponse:
        start = time.perf_counter()
        hits = self.retriever.search(question, self.top_k)
        retrieved = [hit.chunk.key for hit in hits]
        if not hits or coverage(question, hits[0].chunk.text) < self.refusal_threshold:
            return AdapterResponse(
                answer=REFUSAL_TEXT,
                retrieved=retrieved,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        top = hits[0].chunk
        text = top.text
        if len(text) > 800:
            text = text[:800].rstrip() + "…"
        return AdapterResponse(
            answer=text,
            citations=[
                {
                    "doc_id": top.doc_id,
                    "chunk_id": top.chunk_id,
                    "heading": top.heading,
                    "quote": top.text,
                }
            ],
            retrieved=retrieved,
            latency_ms=(time.perf_counter() - start) * 1000,
        )


class HttpAdapter:
    """Generic HTTP JSON adapter.

    Request:  POST <url> {"question": "..."}
    Response: {"answer": "...", "citations": [...], "retrieved": [...],
               "tool_calls": [...], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    """

    def __init__(self, target: dict[str, Any]) -> None:
        self.url = str(target.get("url") or "")
        if not self.url:
            raise ValueError("target.url is required for type=http")
        self.headers = {str(k): str(v) for k, v in (target.get("headers") or {}).items()}
        self.timeout_s = float(target.get("timeout_s", 30))

    def answer(self, question: str) -> AdapterResponse:
        start = time.perf_counter()
        body = json.dumps({"question": question}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read().decode("utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("response JSON must be an object")
            return normalize_payload(payload, (time.perf_counter() - start) * 1000)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            return AdapterResponse(
                latency_ms=(time.perf_counter() - start) * 1000,
                error=str(exc),
            )


def build_adapter(target: dict[str, Any], base_dir: Path) -> DemoRAG | HttpAdapter:
    kind = target.get("type", "demo")
    if kind == "demo":
        return DemoRAG(target, base_dir)
    if kind == "http":
        return HttpAdapter(target)
    raise ValueError(f"unsupported target type: {kind!r}")
