from __future__ import annotations

import pytest

from pilotcheck.retrieval import (
    BM25Index,
    Chunk,
    HashingDenseIndex,
    HybridRetriever,
    chunk_document,
    load_chunks,
)

DOC = """# 云杉手册

## 保修
主机享受 2 年保修，电池享受 1 年保修。申请保修需要提供订单号和序列号。

## 退换货
签收后 7 天内可以无理由退货。退款通常 1-3 个工作日到账。
"""


def test_chunk_document_heading_strategy_keeps_heading_and_bounds():
    chunks = chunk_document("manual.md", DOC, chunk_size=60, chunk_overlap=10)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert all(c.doc_id == "manual.md" for c in chunks)
    assert all(len(c.text) <= 60 for c in chunks)
    headings = [c.heading for c in chunks]
    assert "保修" in headings and "退换货" in headings


def test_chunk_document_fixed_strategy_and_validation():
    fixed = chunk_document("a.txt", "x" * 25, chunk_size=10, chunk_overlap=5, strategy="fixed")
    assert len(fixed) >= 3
    assert fixed[0].heading == ""
    with pytest.raises(ValueError):
        chunk_document("a.txt", "text", strategy="unknown")
    with pytest.raises(ValueError):
        chunk_document("a.txt", "text", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_document("a.txt", "text", chunk_size=10, chunk_overlap=10)


def test_load_chunks_missing_and_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        load_chunks(empty)


def test_bm25_and_dense_rank_relevant_chunk_first():
    chunks = chunk_document("manual.md", DOC, chunk_size=200, chunk_overlap=0)
    query = "保修需要提供什么"

    bm25 = BM25Index(chunks)
    scores = bm25.scores(query)
    assert len(scores) == len(chunks)
    assert max(range(len(scores)), key=lambda i: scores[i]) == 0

    dense = HashingDenseIndex(chunks)
    dscores = dense.scores(query)
    assert len(dscores) == len(chunks)
    assert max(range(len(dscores)), key=lambda i: dscores[i]) == 0


def test_hybrid_retriever_modes_rerank_and_top_k():
    chunks = chunk_document("manual.md", DOC, chunk_size=200, chunk_overlap=0)
    for mode in ("bm25", "dense", "hybrid"):
        hits = HybridRetriever(chunks, mode=mode).search("退款多久到账", top_k=1)
        assert len(hits) == 1
        assert "退款" in hits[0].chunk.text
        assert isinstance(hits[0].chunk, Chunk)

    hits = HybridRetriever(chunks, mode="hybrid", rerank="lexical").search("7 天无理由退货", top_k=2)
    assert len(hits) == 2
    assert "无理由退货" in hits[0].chunk.text
    assert HybridRetriever([]).search("anything") == []
    with pytest.raises(ValueError):
        HybridRetriever(chunks, mode="bad")
    with pytest.raises(ValueError):
        HybridRetriever(chunks, rerank="bad")
