"""Text helpers shared by the rule judge, retrieval demo and dataset checks.

The helpers intentionally avoid third-party NLP dependencies so the workbench can
run offline. Chinese is tokenised into character bigrams plus latin/number words.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-zA-Z0-9][a-zA-Z0-9._+%\-]*")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_SENTENCE_RE = re.compile(r"[。！？!?；;\n]+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[#>\-*•]+\s*|\d+[.)、]\s*)")

REFUSAL_MARKERS = (
    "无法回答",
    "无法确定",
    "无法判断",
    "无法提供",
    "没有找到",
    "未找到",
    "资料中没有",
    "资料中未",
    "未提及",
    "没有提到",
    "不知道",
    "不能回答",
    "无法为您",
    "没有相关信息",
)


def normalize(text: str) -> str:
    """Unicode-normalise and lowercase text for comparisons."""

    return unicodedata.normalize("NFKC", text or "").lower()


def tokenize(text: str) -> list[str]:
    """Chinese character bigrams + lowercase latin/number words."""

    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text or ""):
        part = normalize(match.group(0))
        if _CJK_RE.match(part):
            if len(part) == 1:
                tokens.append(part)
            else:
                tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


def is_refusal(answer: str) -> bool:
    """Heuristic refusal detector used by the rule judge."""

    text = normalize(answer).strip()
    if not text:
        return False
    return any(marker in text for marker in REFUSAL_MARKERS)


def split_sentences(text: str) -> list[str]:
    """Split answer text into candidate claims (sentences)."""

    sentences: list[str] = []
    for raw in _SENTENCE_RE.split(text or ""):
        cleaned = _BULLET_PREFIX_RE.sub("", raw).strip()
        if len(cleaned) < 4:
            continue
        if all(ch in "# -*_`" for ch in cleaned):
            continue
        sentences.append(cleaned)
    return sentences


def support_score(claim: str, quote: str) -> float:
    """Rule-side lexical support score in [0, 1].

    This is deliberately conservative: a claim is considered supported when a
    cited quote covers a large share of the claim's character bigrams/words.
    """

    claim_tokens = set(tokenize(claim))
    if not claim_tokens:
        return 0.0
    quote_tokens = set(tokenize(quote))
    if not quote_tokens:
        return 0.0
    return len(claim_tokens & quote_tokens) / len(claim_tokens)


def coverage(query: str, text: str) -> float:
    """Share of query tokens present in text."""

    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    return len(query_tokens & set(tokenize(text))) / len(query_tokens)


def keyword_present(answer: str, keyword: str) -> bool:
    compact_keyword = re.sub(r"\s+", "", normalize(keyword))
    compact_answer = re.sub(r"\s+", "", normalize(answer))
    if not compact_keyword:
        return True
    return compact_keyword in compact_answer
