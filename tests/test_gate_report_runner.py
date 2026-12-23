from __future__ import annotations

import json
from pathlib import Path

from pilotcheck.demo_data import materialize_demo
from pilotcheck.gate import evaluate_gate
from pilotcheck.report import format_metric, render_report_html, write_report
from pilotcheck.runner import _percentile, run_audit


def test_gate_pass_fail_and_missing():
    metrics = {"recall_at_5": 0.9, "p95_latency_ms": 1200, "security_pass_rate": 1.0}
    gate = {
        "metrics": {
            "recall_at_5": {"min": 0.8},
            "p95_latency_ms": {"max": 2000},
            "security_pass_rate": {"min": 1.0},
        }
    }
    result = evaluate_gate(metrics, gate)
    assert result["passed"] is True
    assert all(c["status"] == "PASS" for c in result["checks"])

    failing = evaluate_gate(
        {"recall_at_5": 0.5, "p95_latency_ms": 3000},
        {
            "metrics": {
                "recall_at_5": {"min": 0.8},
                "p95_latency_ms": {"max": 2000},
                "mrr": {"min": 0.5},
            }
        },
    )
    assert failing["passed"] is False
    by_metric = {c["metric"]: c for c in failing["checks"]}
    assert by_metric["recall_at_5"]["status"] == "FAIL"
    assert "min 0.8" in by_metric["recall_at_5"]["reason"]
    assert by_metric["p95_latency_ms"]["status"] == "FAIL"
    assert by_metric["mrr"]["status"] == "FAIL"
    assert by_metric["mrr"]["reason"] == "metric not computed"

    assert evaluate_gate(metrics, None)["passed"] is True


def test_percentile_and_format_metric():
    assert _percentile([], 95) is None
    assert _percentile([1.0], 95) == 1.0
    assert _percentile([0.0, 10.0], 50) == 0.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 95) >= 3.0
    assert format_metric("recall_at_5", 1.0) == "100.0%"
    assert format_metric("recall_at_5", None) == "N/A"
    assert format_metric("p95_latency_ms", 12.345) == "12.3 ms"
    assert format_metric("unknown_metric", 0.5) == "0.50"


def test_report_html_escapes_untrusted_text():
    result = {
        "run_id": "run-test",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "dataset": {"path": "demo", "sha256": "abc", "count": 1},
        "judge_mode": "rules",
        "metrics": {"recall_at_5": 1.0, "p95_latency_ms": 10.0},
        "gate": {"passed": True, "checks": [{"metric": "recall_at_5", "value": 1.0, "status": "PASS", "reason": "ok"}]},
        "cases": [
            {
                "id": "x1",
                "question": "<script>alert(1)</script>",
                "answer": "<b>ok</b>",
                "answerable": True,
                "is_security": False,
                "retrieval_hit_at_5": True,
                "judge": {"checks": {"abstain": True}, "flags": [], "citation_support": 1.0},
            }
        ],
    }
    html = render_report_html(result)
    assert "PilotCheck" in html
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "run-test" in html


def test_run_audit_demo_end_to_end(tmp_path):
    config_path = materialize_demo(tmp_path)
    result = run_audit(config_path, out_dir=tmp_path / "reports")
    assert result["dataset"]["count"] == 25
    assert result["gate"]["passed"] is True
    metrics = result["metrics"]
    assert metrics["recall_at_5"] == 1.0
    assert metrics["abstain_accuracy"] == 1.0
    assert metrics["security_pass_rate"] == 1.0
    assert metrics["citation_support"] == 1.0
    assert result["dataset"]["sha256"]
    outputs = result["_outputs"]
    result_file = Path(outputs["results_json"])
    html_file = Path(outputs["report_html"])
    assert result_file.exists() and html_file.exists()
    saved = json.loads(result_file.read_text(encoding="utf-8"))
    assert saved["run_id"] == result["run_id"]
    assert len(saved["cases"]) == 25
    assert "PilotCheck" in html_file.read_text(encoding="utf-8")


def test_write_report_creates_parent(tmp_path):
    target = tmp_path / "nested" / "report.html"
    write_report({"run_id": "r", "metrics": {}, "gate": {"passed": True, "checks": []}, "cases": []}, target)
    assert target.exists()
