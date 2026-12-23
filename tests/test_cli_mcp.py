from __future__ import annotations

import io
import json

from pilotcheck.cli import main
from pilotcheck.config import load_config
from pilotcheck.demo_data import materialize_demo
from pilotcheck.mcp_server import handle_message, serve_stdio
from pilotcheck.runner import run_audit


def test_cli_init_and_overwrite_guard(tmp_path, capsys):
    cfg = tmp_path / "pilotcheck.yaml"
    assert main(["init", str(cfg)]) == 0
    assert cfg.exists()
    assert load_config(cfg)["target"]["type"] == "http"

    assert main(["init", str(cfg)]) == 1
    assert "already exists" in capsys.readouterr().out

    assert main(["init", "--force", str(cfg)]) == 0


def test_cli_demo_and_diff(tmp_path, capsys):
    workdir = tmp_path / "demo"
    out = tmp_path / "reports"
    assert main(["demo", "--workdir", str(workdir), "--out", str(out)]) == 0
    output = capsys.readouterr().out
    assert "gate passed: True" in output
    assert (out / "results.json").exists()
    assert (out / "report.html").exists()

    assert main(["diff", str(out / "results.json"), str(out / "results.json")]) == 0
    diff_out = capsys.readouterr().out
    assert "delta=0.0" in diff_out


def test_mcp_initialize_list_and_metric_explain(tmp_path):
    init = handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        root=tmp_path,
    )
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["serverInfo"]["name"] == "pilotcheck"

    listed = handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, root=tmp_path)
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert {"run_audit", "get_report", "diff_runs", "list_failures", "explain_metric"} <= names

    explained = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "explain_metric", "arguments": {"metric": "recall_at_5"}},
        },
        root=tmp_path,
    )
    payload = json.loads(explained["result"]["content"][0]["text"])
    assert "前 5" in payload["definition"]
    assert explained["result"]["isError"] is False

    unknown = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "explain_metric", "arguments": {"metric": "nope"}},
        },
        root=tmp_path,
    )
    assert unknown["result"]["isError"] is True

    assert handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}, root=tmp_path) is None
    missing = handle_message({"jsonrpc": "2.0", "id": 5, "method": "nope"}, root=tmp_path)
    assert missing["error"]["code"] == -32601


def _call(root, name, arguments):
    response = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
        root=root,
    )
    result = response["result"]
    text = result["content"][0]["text"]
    if result["isError"]:
        return True, text
    return False, json.loads(text)


def test_mcp_audit_report_diff_failures_and_path_guard(tmp_path):
    materialize_demo(tmp_path)
    is_error, payload = _call(tmp_path, "run_audit", {"config": "pilotcheck.yaml", "out_dir": "reports/mcp"})
    assert is_error is False
    assert payload["gate"]["passed"] is True
    assert payload["cases"] == 25

    results_path = "reports/mcp/results.json"
    is_error, report = _call(tmp_path, "get_report", {"results": results_path})
    assert is_error is False
    assert report["metrics"]["recall_at_5"] == 1.0

    is_error, diff = _call(tmp_path, "diff_runs", {"baseline": results_path, "current": results_path})
    assert is_error is False
    assert all(item["delta"] == 0.0 for item in diff["metrics"].values())

    is_error, failures = _call(tmp_path, "list_failures", {"results": results_path})
    assert is_error is False
    assert failures["count"] == 0

    is_error, escaped = _call(tmp_path, "get_report", {"results": "../outside.json"})
    assert is_error is True
    assert "escapes MCP root" in escaped

    # Stdio framing: process a notification (no reply) then a request.
    stdin = io.StringIO(
        "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"})
        + "\n"
    )
    stdout = io.StringIO()
    serve_stdio(stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["id"] == 7 and lines[0]["result"] == {}


def test_mcp_audit_failure_returns_is_error(tmp_path):
    is_error, text = _call(tmp_path, "run_audit", {"config": "missing.yaml"})
    assert is_error is True
    assert "FileNotFoundError" in text
