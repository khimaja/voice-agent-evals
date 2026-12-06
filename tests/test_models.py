import json

import pytest

from voice_agent_evals.models import Turn, load_calls


def test_load_examples_dir(examples):
    calls = load_calls(examples / "calls")
    assert len(calls) == 8
    assert {c.language for c in calls} == {"en", "hi", "te"}


def test_load_jsonl(examples):
    calls = load_calls(examples / "ab" / "prompt_v1.jsonl")
    assert [c.call_id for c in calls] == ["ab_001", "ab_002", "ab_003"]


def test_rejects_end_before_start():
    with pytest.raises(ValueError):
        Turn(speaker="user", text="hi", start_ms=100, end_ms=50)


def test_duplicate_call_ids(tmp_path):
    rec = {"call_id": "x", "turns": []}
    (tmp_path / "a.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_calls(tmp_path)
