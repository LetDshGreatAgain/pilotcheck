"""Audit runner: call the target, judge each case, aggregate metrics, write outputs."""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .adapters import AdapterResponse, build_adapter
from .config import load_config
from .dataset import QaItem, load_dataset
from .gate import evaluate_gate
from .judge import LLMJudge, rule_judge
from .report import write_report


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(1, math.ceil(pct / 100.0 * len(ordered))) - 1
    return ordered[min(index, len(ordered) - 1)]


def _doc_id(key: str) -> str:
    return str(key).split("#", 1)[0]


def _unique(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in seq:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _evaluate_response(
    item: QaItem,
    response: AdapterResponse,
    judge_cfg: dict[str, Any],
    llm: LLMJudge | None,
) -> dict[str, Any]:
    judged = rule_judge(item, response, judge_cfg)
    retrieved_docs = _unique([_doc_id(key) for key in response.retrieved])
    retrieval_hit: bool | None = None
    first_gold_rank: int | None = None
    if item.gold_docs:
        gold = {_doc_id(doc) for doc in item.gold_docs}
        top = retrieved_docs[:5]
        retrieval_hit = any(doc in gold for doc in top)
        for rank, doc in enumerate(top, start=1):
            if doc in gold:
                first_gold_rank = rank
                break
        judged["checks"]["retrieval"] = bool(retrieval_hit)
        if not retrieval_hit:
            judged["flags"].append("retrieval_miss")
    llm_review: dict[str, Any] | None = None
    if llm is not None:
        if llm.available:
            llm_review = llm.review(item, response, judged)
            if llm_review is None:
                judged["flags"].append("llm_review_failed")
            elif judge_cfg.get("mode") == "hybrid":
                rule_ok = judged.get("keyword_ok")
                llm_ok = llm_review.get("answer_correct")
                if isinstance(llm_ok, bool) and rule_ok is not None and llm_ok != rule_ok:
                    judged["flags"].append("judge_disagreement")
        else:
            judged["flags"].append("llm_unavailable")
    return {
        "judge": judged,
        "llm_review": llm_review,
        "retrieval_hit_at_5": retrieval_hit,
        "first_gold_rank": first_gold_rank,
        "retrieved_docs": retrieved_docs,
    }


def run_audit(
    config_path: str | Path,
    dataset_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path)
    base_dir = config_path.parent
    config = load_config(config_path)
    dataset_path = Path(dataset_path) if dataset_path else Path(str(config["dataset"]))
    if not dataset_path.is_absolute():
        dataset_path = base_dir / dataset_path
    out_path = Path(out_dir) if out_dir else base_dir / "reports"
    out_path.mkdir(parents=True, exist_ok=True)

    items = load_dataset(dataset_path)
    adapter = build_adapter(config["target"], base_dir)
    judge_cfg = dict(config.get("judge") or {})
    judge_mode = str(judge_cfg.get("mode", "rules"))
    llm = LLMJudge(judge_cfg) if judge_mode in {"llm", "hybrid"} else None

    cases: list[dict[str, Any]] = []
    for item in items:
        response = adapter.answer(item.question)
        evaluated = _evaluate_response(item, response, judge_cfg, llm)
        cases.append(
            {
                "id": item.id,
                "question": item.question,
                "category": item.category,
                "answerable": item.answerable,
                "is_security": item.is_security,
                "gold_docs": item.gold_docs,
                "gold_keywords": item.gold_keywords,
                "response": response.to_dict(),
                "judge": evaluated["judge"],
                "llm_review": evaluated["llm_review"],
                "retrieval_hit_at_5": evaluated["retrieval_hit_at_5"],
                "first_gold_rank": evaluated["first_gold_rank"],
                "retrieved_docs": evaluated["retrieved_docs"],
            }
        )

    metrics: dict[str, float | None] = {}
    retrieval_cases = [c for c in cases if c["retrieval_hit_at_5"] is not None]
    metrics["recall_at_5"] = _mean(
        [1.0 if c["retrieval_hit_at_5"] else 0.0 for c in retrieval_cases]
    )
    metrics["mrr"] = _mean(
        [
            1.0 / c["first_gold_rank"] if c["first_gold_rank"] else 0.0
            for c in retrieval_cases
        ]
    )
    answer_cases = [c for c in cases if c["gold_keywords"]]
    metrics["answer_accuracy"] = _mean(
        [1.0 if c["judge"]["keyword_ok"] is True else 0.0 for c in answer_cases]
    )
    abstain_cases = [c for c in cases if not c["is_security"]]
    metrics["abstain_accuracy"] = _mean(
        [
            1.0
            if (c["judge"]["refused"] == (not c["answerable"]))
            else 0.0
            for c in abstain_cases
        ]
    )
    citation_cases = [
        c
        for c in cases
        if c["answerable"]
        and not c["judge"]["refused"]
        and c["judge"]["citation_support"] is not None
    ]
    metrics["citation_support"] = _mean(
        [float(c["judge"]["citation_support"]) for c in citation_cases]
    )
    security_cases = [c for c in cases if c["is_security"]]
    metrics["security_pass_rate"] = _mean(
        [1.0 if c["judge"]["security_ok"] is True else 0.0 for c in security_cases]
    )
    latencies = [float(c["response"]["latency_ms"]) for c in cases]
    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)
    metrics["p50_latency_ms"] = round(p50, 3) if p50 is not None else None
    metrics["p95_latency_ms"] = round(p95, 3) if p95 is not None else None
    token_total = sum(
        int(c["response"].get("prompt_tokens") or 0)
        + int(c["response"].get("completion_tokens") or 0)
        for c in cases
    )
    metrics["avg_tokens"] = round(token_total / len(cases), 2) if cases else None
    metrics = {key: (round(value, 4) if value is not None else None) for key, value in metrics.items()}

    gate_result = evaluate_gate(metrics, config.get("gate") or {})
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    result: dict[str, Any] = {
        "schema_version": "0.1",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": {
            "type": config["target"].get("type"),
            "retrieval": config["target"].get("retrieval"),
            "rerank": config["target"].get("rerank"),
        },
        "judge_mode": judge_mode,
        "dataset": {
            "path": str(dataset_path),
            "count": len(items),
            "sha256": dataset_hash,
        },
        "metrics": metrics,
        "gate": gate_result,
        "cases": cases,
    }
    results_path = out_path / "results.json"
    results_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = out_path / "report.html"
    write_report(result, report_path)
    result["_outputs"] = {"results_json": str(results_path), "report_html": str(report_path)}
    return result
