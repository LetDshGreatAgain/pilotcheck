"""Quality gate evaluation."""

from __future__ import annotations

from typing import Any


def evaluate_gate(metrics: dict[str, Any], gate: dict[str, Any] | None) -> dict[str, Any]:
    rules = (gate or {}).get("metrics") or {}
    checks: list[dict[str, Any]] = []
    for name, rule in rules.items():
        rule = rule or {}
        value = metrics.get(name)
        status = "PASS"
        reasons: list[str] = []
        if value is None:
            status = "FAIL"
            reasons.append("metric not computed")
        else:
            if "min" in rule and value < float(rule["min"]):
                reasons.append(f"{value} < min {rule['min']}")
            if "max" in rule and value > float(rule["max"]):
                reasons.append(f"{value} > max {rule['max']}")
            if reasons:
                status = "FAIL"
        checks.append(
            {
                "metric": name,
                "value": value,
                "min": rule.get("min"),
                "max": rule.get("max"),
                "status": status,
                "reason": "; ".join(reasons) if reasons else "ok",
            }
        )
    return {"passed": all(check["status"] == "PASS" for check in checks), "checks": checks}
