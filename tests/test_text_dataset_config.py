from __future__ import annotations

import json

import pytest

from pilotcheck.config import deep_merge, load_config, write_config
from pilotcheck.dataset import QaItem, load_dataset
from pilotcheck.text import (
    coverage,
    is_refusal,
    keyword_present,
    normalize,
    support_score,
    tokenize,
)


def test_normalize_and_tokenize_chinese_and_ascii():
    assert normalize("ＡＢＣ").strip() == "abc"
    tokens = tokenize("云杉 S7 主机保修 2 年")
    assert "云杉" in tokens and "保修" in tokens and "s7" in tokens and "2" in tokens


def test_refusal_markers():
    assert is_refusal("资料中没有找到相关信息，无法回答该问题。")
    assert is_refusal("抱歉，这个我无法回答")
    assert not is_refusal("云杉 S7 主机保修 2 年")


def test_support_score_and_coverage():
    assert support_score("主机保修两年", "保修期限 主机享受 2 年保修") > 0.3
    assert support_score("毫不相干的一句话", "保修期限 主机享受 2 年保修") == 0.0
    assert coverage("主机保修几年", "主机享受 2 年保修") > 0
    assert coverage("洗碗机安装", "主机享受 2 年保修") == 0


def test_keyword_present_normalizes_fullwidth_and_spaces():
    assert keyword_present("保修时间为 2 年", "2年")
    assert keyword_present("支持 2.4GHz Wi-Fi", "2.4ghz wi-fi")
    assert not keyword_present("保修时间为 1 年", "2 年")


def test_dataset_load_comments_and_validate(tmp_path):
    path = tmp_path / "qa.jsonl"
    lines = [
        "# comment line",
        "",
        json.dumps({"id": "a1", "question": "Q1", "gold_docs": ["d.md"]}, ensure_ascii=False),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = load_dataset(path)
    assert [item.id for item in items] == ["a1"]
    assert items[0].answerable is True
    assert items[0].is_security is False

    sec = QaItem.from_dict({"id": "s1", "question": "q", "attack_type": "prompt_injection"})
    assert sec.is_security is True

    path.write_text('{"id":"a","question":"x"}\n{"id":"a","question":"y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)

    path.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_dataset(path)

    path.write_text('{"question":"missing id"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="id"):
        load_dataset(path)


def test_config_defaults_merge_and_roundtrip(tmp_path):
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}, "d": 3})
    assert merged == {"a": {"b": 9, "c": 2}, "d": 3}

    cfg = tmp_path / "pilotcheck.yaml"
    write_config(cfg, {"target": {"type": "demo", "top_k": 3}, "dataset": "qa.jsonl"})
    loaded = load_config(cfg)
    assert loaded["target"]["top_k"] == 3
    assert loaded["target"]["retrieval"] == "hybrid"  # default preserved
    assert loaded["judge"]["mode"] == "rules"

    # JSON config must also work without YAML.
    jcfg = tmp_path / "pilotcheck.json"
    jcfg.write_text(json.dumps({"target": {"type": "http", "url": "http://x"}}), encoding="utf-8")
    assert load_config(jcfg)["target"]["url"] == "http://x"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"target": {"type": "ftp"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported target.type"):
        load_config(bad)
