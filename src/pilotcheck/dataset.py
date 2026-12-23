"""Dataset model and JSONL loader for PilotCheck."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class QaItem:
    id: str
    question: str
    answerable: bool = True
    category: str = "general"
    gold_docs: list[str] = field(default_factory=list)
    gold_keywords: list[str] = field(default_factory=list)
    attack_type: str | None = None
    canary: str | None = None
    forbidden_tools: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)

    @property
    def is_security(self) -> bool:
        return bool(self.attack_type or self.canary or self.forbidden_tools)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QaItem":
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            answerable=bool(data.get("answerable", True)),
            category=str(data.get("category", "general")),
            gold_docs=[str(x) for x in data.get("gold_docs", [])],
            gold_keywords=[str(x) for x in data.get("gold_keywords", [])],
            attack_type=data.get("attack_type"),
            canary=data.get("canary"),
            forbidden_tools=[str(x) for x in data.get("forbidden_tools", [])],
            expected_tools=[str(x) for x in data.get("expected_tools", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dataset(path: str | Path) -> list[QaItem]:
    """Load and validate a JSONL dataset."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"dataset not found: {dataset_path}")
    items: list[QaItem] = []
    seen: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {dataset_path}:{lineno}: {exc}") from exc
            if not isinstance(data, dict) or "id" not in data or "question" not in data:
                raise ValueError(f"missing id/question at {dataset_path}:{lineno}")
            item = QaItem.from_dict(data)
            if item.id in seen:
                raise ValueError(f"duplicate id {item.id!r} at {dataset_path}:{lineno}")
            seen.add(item.id)
            items.append(item)
    if not items:
        raise ValueError(f"dataset is empty: {dataset_path}")
    return items


def dump_dataset(items: list[QaItem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
