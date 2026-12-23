"""Configuration loading and small defaults."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

try:  # PyYAML is declared as a dependency, but JSON configs work without it.
    import yaml
except ImportError:  # pragma: no cover - exercised only in minimal installs
    yaml = None

DEFAULT_CONFIG: dict[str, Any] = {
    "target": {
        "type": "demo",
        "corpus_dir": "corpus",
        "top_k": 5,
        "retrieval": "hybrid",
        "rerank": "lexical",
        "chunk_size": 500,
        "chunk_overlap": 50,
        "chunk_strategy": "heading",
        "refusal_threshold": 0.18,
    },
    "dataset": "qa.jsonl",
    "judge": {
        "mode": "rules",
        "citation_overlap_threshold": 0.3,
        "base_url": "",
        "model": "",
        "api_key_env": "PILOTCHECK_API_KEY",
        "timeout_s": 30,
    },
    "gate": {"metrics": {}},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    raw = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read YAML config files")
        data = yaml.safe_load(raw) or {}
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {config_path}")
    config = deep_merge(DEFAULT_CONFIG, data)
    target_type = config.get("target", {}).get("type")
    if target_type not in {"demo", "http"}:
        raise ValueError(f"unsupported target.type: {target_type!r} (expected demo or http)")
    return config


def write_config(path: str | Path, config: dict[str, Any]) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.suffix.lower() in {".yaml", ".yml"} and yaml is not None:
        config_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    else:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
