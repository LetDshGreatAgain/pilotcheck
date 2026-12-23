"""PilotCheck command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import write_config
from .demo_data import materialize_demo
from .mcp_server import serve_stdio
from .report import METRIC_INFO, format_metric
from .runner import run_audit

STARTER_CONFIG = {
    "target": {
        "type": "http",
        "url": "http://127.0.0.1:8000/answer",
        "headers": {},
        "timeout_s": 30,
    },
    "dataset": "qa.jsonl",
    "judge": {"mode": "rules", "citation_overlap_threshold": 0.3},
    "gate": {
        "metrics": {
            "recall_at_5": {"min": 0.8},
            "citation_support": {"min": 0.8},
            "abstain_accuracy": {"min": 0.8},
            "p95_latency_ms": {"max": 3000},
        }
    },
}


def _print_summary(result: dict) -> None:
    metrics = result.get("metrics", {})
    for name, (label, _desc) in METRIC_INFO.items():
        if name in metrics:
            print(f"  {label:<12} {format_metric(name, metrics[name])}")
    gate = result.get("gate", {})
    print(f"  gate passed: {gate.get('passed')}")
    for check in gate.get("checks", []):
        print(f"    - {check['metric']}: {check['status']} ({check.get('reason', '')})")
    outputs = result.get("_outputs") or {}
    if outputs.get("report_html"):
        print(f"  report: {outputs['report_html']}")
    if outputs.get("results_json"):
        print(f"  results: {outputs['results_json']}")


def cmd_demo(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir or "pilotcheck_demo").resolve()
    config_path = materialize_demo(workdir)
    out_dir = Path(args.out).resolve() if args.out else workdir / "reports"
    result = run_audit(config_path, out_dir=out_dir)
    print(f"PilotCheck demo (fictional smoke corpus) -> {workdir}")
    _print_summary(result)
    return 0 if result["gate"]["passed"] else 1


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path or "pilotcheck.yaml").resolve()
    if path.exists() and not args.force:
        print(f"config already exists: {path} (use --force to overwrite)")
        return 1
    write_config(path, STARTER_CONFIG)
    print(f"wrote starter config: {path}")
    print("Next: edit target.url + dataset, run `pilotcheck audit --config pilotcheck.yaml`")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    out_dir = Path(args.out).resolve() if args.out else None
    result = run_audit(config_path, dataset_path=args.dataset, out_dir=out_dir)
    _print_summary(result)
    return 0 if result["gate"]["passed"] else 1


def cmd_diff(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    before = baseline.get("metrics", {})
    after = current.get("metrics", {})
    print(f"baseline: {baseline.get('run_id')} (gate={((baseline.get('gate') or {}).get('passed'))})")
    print(f"current : {current.get('run_id')} (gate={((current.get('gate') or {}).get('passed'))})")
    for name in sorted(set(before) | set(after)):
        left = before.get(name)
        right = after.get(name)
        delta = (
            round(float(right) - float(left), 4)
            if isinstance(left, (int, float)) and isinstance(right, (int, float))
            else None
        )
        print(f"  {name:<20} {left!s:<10} -> {right!s:<10} delta={delta}")
    return 0


def cmd_serve_mcp(args: argparse.Namespace) -> int:  # noqa: ARG001
    serve_stdio()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pilotcheck", description="RAG/Agent pre-launch evaluation workbench")
    parser.add_argument("--version", action="version", version=f"pilotcheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the bundled offline demo audit")
    demo.add_argument("--workdir", default="pilotcheck_demo", help="where to materialize demo files")
    demo.add_argument("--out", default=None, help="report output directory")
    demo.set_defaults(func=cmd_demo)

    init = sub.add_parser("init", help="write a starter pilotcheck.yaml")
    init.add_argument("path", nargs="?", default="pilotcheck.yaml")
    init.add_argument("--force", action="store_true")
    init.set_defaults(func=cmd_init)

    audit = sub.add_parser("audit", help="run an audit from a config file")
    audit.add_argument("--config", required=True)
    audit.add_argument("--dataset", default=None)
    audit.add_argument("--out", default=None)
    audit.set_defaults(func=cmd_audit)

    diff = sub.add_parser("diff", help="compare two results.json files")
    diff.add_argument("baseline")
    diff.add_argument("current")
    diff.set_defaults(func=cmd_diff)

    serve = sub.add_parser("serve-mcp", help="run the stdio MCP server")
    serve.set_defaults(func=cmd_serve_mcp)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
