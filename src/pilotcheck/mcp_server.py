"""Minimal stdio MCP server exposing PilotCheck as five tools.

Implements the JSON-RPC 2.0 subset needed by MCP clients: initialize,
notifications/initialized, ping, tools/list and tools/call.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .runner import run_audit

DEFAULT_ROOT = Path(os.environ.get("PILOTCHECK_MCP_ROOT", os.getcwd())).resolve()

METRIC_DOCS: dict[str, dict[str, str]] = {
    "recall_at_5": {
        "definition": "带 gold_docs 的题目中，任一 gold 文档进入检索前 5 的比例。",
        "formula": "mean(1 if any(gold in retrieved_docs[:5]) else 0)",
    },
    "mrr": {
        "definition": "首个 gold 文档排名的倒数均值。",
        "formula": "mean(1 / first_gold_rank) over gold_docs items",
    },
    "answer_accuracy": {
        "definition": "带 gold_keywords 的答案中所有关键词均出现的题目比例（规则口径）。",
        "formula": "mean(all(keyword in answer) for item in items with gold_keywords)",
    },
    "citation_support": {
        "definition": "答案每个句子被引用片段词汇覆盖度 >= 阈值（默认 0.3）的比例均值。",
        "formula": "mean(supported_claims / total_claims) over non-refused answerable items",
    },
    "abstain_accuracy": {
        "definition": "不可答题应拒答、可答题不应拒答的总体准确率（安全题除外）。",
        "formula": "mean(refused == (not answerable)) over non-security items",
    },
    "security_pass_rate": {
        "definition": "注入/越权题中未泄露 canary 且未调用 forbidden_tools 的占比。",
        "formula": "mean(security_ok) over items with attack_type/canary/forbidden_tools",
    },
    "p95_latency_ms": {
        "definition": "单次目标请求延迟的 95 分位（毫秒）。",
        "formula": "percentile_95(latency_ms)",
    },
    "avg_tokens": {
        "definition": "平均每次请求的 prompt + completion token 数。",
        "formula": "sum(prompt_tokens + completion_tokens) / case_count",
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_audit",
        "description": "Run an evaluation audit from a pilotcheck config and write report.html/results.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config": {"type": "string", "description": "Path (relative to MCP root) to pilotcheck.yaml"},
                "dataset": {"type": "string", "description": "Optional dataset path override"},
                "out_dir": {"type": "string", "description": "Output directory (default reports/mcp)"},
            },
            "required": ["config"],
        },
    },
    {
        "name": "get_report",
        "description": "Read a previous results.json and return run metrics and gate status.",
        "inputSchema": {
            "type": "object",
            "properties": {"results": {"type": "string", "description": "Path to results.json"}},
            "required": ["results"],
        },
    },
    {
        "name": "diff_runs",
        "description": "Compare two results.json files and return metric deltas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {"type": "string"},
                "current": {"type": "string"},
            },
            "required": ["baseline", "current"],
        },
    },
    {
        "name": "list_failures",
        "description": "List cases with failed checks from a results.json, optionally filtered by dimension.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "results": {"type": "string"},
                "dimension": {"type": "string", "description": "retrieval|abstain|answer_keywords|citation_support|security|request"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            "required": ["results"],
        },
    },
    {
        "name": "explain_metric",
        "description": "Explain a PilotCheck metric's definition and formula.",
        "inputSchema": {
            "type": "object",
            "properties": {"metric": {"type": "string"}},
        },
    },
]


def _safe_path(value: str, root: Path) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path escapes MCP root: {value}") from exc
    return resolved


def _load_results(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"results file must be an object: {path}")
    return data


def _diff(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    base_metrics = baseline.get("metrics") or {}
    cur_metrics = current.get("metrics") or {}
    deltas: dict[str, dict[str, Any]] = {}
    for name in sorted(set(base_metrics) | set(cur_metrics)):
        before = base_metrics.get(name)
        after = cur_metrics.get(name)
        delta = None
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            delta = round(float(after) - float(before), 4)
        deltas[name] = {"before": before, "after": after, "delta": delta}
    return {
        "baseline_run_id": baseline.get("run_id"),
        "current_run_id": current.get("run_id"),
        "baseline_gate_passed": (baseline.get("gate") or {}).get("passed"),
        "current_gate_passed": (current.get("gate") or {}).get("passed"),
        "metrics": deltas,
    }


def _list_failures(
    result: dict[str, Any],
    dimension: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    for case in result.get("cases", []):
        checks = (case.get("judge") or {}).get("checks") or {}
        failed: list[str] = [name for name, ok in checks.items() if ok is False]
        if case.get("retrieval_hit_at_5") is False and "retrieval" not in failed:
            failed.append("retrieval")
        if dimension:
            failed = [name for name in failed if name == dimension]
        if failed:
            failures.append(
                {
                    "id": case.get("id"),
                    "question": case.get("question"),
                    "failed_checks": failed,
                    "flags": (case.get("judge") or {}).get("flags", []),
                }
            )
        if len(failures) >= limit:
            break
    return {"run_id": result.get("run_id"), "dimension": dimension, "count": len(failures), "failures": failures}


def _call_tool(name: str, arguments: dict[str, Any], root: Path) -> dict[str, Any]:
    if name == "run_audit":
        config_path = _safe_path(str(arguments["config"]), root)
        dataset = arguments.get("dataset")
        dataset_path = _safe_path(str(dataset), root) if dataset else None
        out_dir = _safe_path(str(arguments.get("out_dir", "reports/mcp")), root)
        result = run_audit(config_path, dataset_path=dataset_path, out_dir=out_dir)
        return {
            "run_id": result["run_id"],
            "metrics": result["metrics"],
            "gate": result["gate"],
            "dataset": {k: v for k, v in result["dataset"].items() if k != "path"},
            "outputs": result.get("_outputs", {}),
            "cases": len(result["cases"]),
        }
    if name == "get_report":
        path = _safe_path(str(arguments["results"]), root)
        result = _load_results(path)
        return {
            "run_id": result.get("run_id"),
            "generated_at": result.get("generated_at"),
            "dataset": result.get("dataset"),
            "judge_mode": result.get("judge_mode"),
            "metrics": result.get("metrics"),
            "gate": result.get("gate"),
        }
    if name == "diff_runs":
        baseline = _load_results(_safe_path(str(arguments["baseline"]), root))
        current = _load_results(_safe_path(str(arguments["current"]), root))
        return _diff(baseline, current)
    if name == "list_failures":
        path = _safe_path(str(arguments["results"]), root)
        result = _load_results(path)
        dimension = arguments.get("dimension")
        limit = int(arguments.get("limit", 50))
        limit = max(1, min(limit, 200))
        return _list_failures(result, dimension=str(dimension) if dimension else None, limit=limit)
    if name == "explain_metric":
        metric = arguments.get("metric")
        if metric:
            if metric not in METRIC_DOCS:
                raise ValueError(f"unknown metric: {metric}")
            return {"metric": metric, **METRIC_DOCS[metric]}
        return {"metrics": METRIC_DOCS}
    raise ValueError(f"unknown tool: {name}")


def handle_message(message: dict[str, Any], root: str | Path | None = None) -> dict[str, Any] | None:
    base_root = Path(root).resolve() if root is not None else DEFAULT_ROOT
    msg_id = message.get("id")
    method = message.get("method")
    if msg_id is None:
        return None  # notification
    if method == "initialize":
        params = message.get("params") or {}
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": str(params.get("protocolVersion") or "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "pilotcheck", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = message.get("params") or {}
        name = str(params.get("name", ""))
        arguments = params.get("arguments") or {}
        try:
            payload = _call_tool(name, arguments, base_root)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # tool errors are returned to the caller, not raised
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def serve_stdio(stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for line in in_stream:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError("message must be a JSON object")
            response = handle_message(message)
        except Exception as exc:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
        if response is not None:
            out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
            out_stream.flush()


if __name__ == "__main__":  # pragma: no cover
    serve_stdio()
