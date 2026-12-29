import json
from types import SimpleNamespace

import pandas as pd
import pytest

from labeling import collect, compare, config, store, submit
from labeling.schema import COMPONENTS, build_system_prompt, parse_label

LABEL = {"type": "bug", "priority": "low", "component": "ui", "is_english": True}
BATCH = {
    "batch_id": "batch_1",
    "source": "train",
    "model": config.MODEL,
    "effort": "medium",
    "prompt_version": "v1",
}


@pytest.fixture(autouse=True)
def temp_paths(tmp_path, monkeypatch):
    """Keep test files away from the real data and the real answer key."""
    monkeypatch.setattr(config, "LABELS_TABLE", str(tmp_path / "labels"))
    monkeypatch.setattr(config, "BATCH_DIR", str(tmp_path / "batches"))
    monkeypatch.setattr(config, "HAND_LABELS_FILE", str(tmp_path / "hand.jsonl"))


def fake_result(issue_id, text, stop_reason="end_turn"):
    """Looks like a batch answer: a thinking block first, then the JSON text."""
    content = [SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)]
    message = SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
    )
    return SimpleNamespace(
        custom_id=str(issue_id), result=SimpleNamespace(type="succeeded", message=message)
    )


def ok_row(issue_id):
    return collect.result_to_row(fake_result(issue_id, json.dumps(LABEL)), BATCH)


def test_prompt_explains_every_component():
    prompt = build_system_prompt()
    assert all(f"- {name}: " in prompt for name in COMPONENTS)


def test_parse_label_rejects_unknown_value():
    assert parse_label(json.dumps(LABEL)) == LABEL
    with pytest.raises(ValueError):
        parse_label(json.dumps(LABEL | {"component": "kitchen"}))


def test_good_answer_becomes_a_label_with_its_cost():
    row = ok_row(7)
    assert (row["issue_id"], row["status"], row["type"]) == (7, "ok", "bug")
    # 1000 input tokens at $0.05 and 100 output tokens at $0.25 per million
    assert row["cost_usd"] == pytest.approx(0.000075)


def test_unusable_answer_has_no_label_but_keeps_its_cost():
    refused = collect.result_to_row(fake_result(1, "", "refusal"), BATCH)
    broken = collect.result_to_row(fake_result(2, "not json"), BATCH)
    assert (refused["status"], broken["status"]) == ("refusal", "invalid_json")
    assert "type" not in refused
    assert refused["cost_usd"] > 0


def test_labels_table_round_trip_and_waiting_batches():
    store.save_batch(BATCH)
    assert store.waiting_batches(store.read_labels()) == [BATCH]

    store.append_labels([ok_row(1), ok_row(2)])
    labels = store.read_labels()
    assert store.waiting_batches(labels) == []
    assert set(store.usable_labels(labels, "train")["issue_id"]) == {1, 2}
    assert store.usable_labels(labels, "eval").empty


def test_pick_issues_skips_labeled_ones():
    issues = pd.DataFrame({"issue_id": [1, 2, 3, 4]})
    done = pd.DataFrame({"issue_id": [1, 3]})
    assert list(submit.pick_issues(issues, done, limit=5)["issue_id"]) == [2, 4]


def test_budget_needs_a_sample_first_then_uses_measured_cost():
    with pytest.raises(SystemExit):
        submit.check_budget(store.read_labels(), count=101, cap_usd=100)

    labels = pd.DataFrame({"cost_usd": [0.01, 0.01]})
    submit.check_budget(labels, count=8, cap_usd=0.11)
    with pytest.raises(SystemExit):
        submit.check_budget(labels, count=10, cap_usd=0.11)


def test_last_hand_label_wins():
    store.save_hand_label({"issue_id": 1, "type": "bug"})
    store.save_hand_label({"issue_id": 1, "type": "task"})
    assert store.read_hand_labels()[1]["type"] == "task"


def test_score_counts_matches_and_leaves_out_other_languages():
    no_label = {"type": None, "priority": None, "component": None, "is_english": False}
    hand = pd.DataFrame(
        [{"issue_id": 1, **LABEL}, {"issue_id": 2, **LABEL}, {"issue_id": 3, **no_label}]
    )
    model = pd.DataFrame(
        [{"issue_id": i, **LABEL} for i in (1, 3)] + [{"issue_id": 2, **LABEL, "priority": "high"}]
    )
    report = compare.score(hand, model)
    assert report["compared"] == 2
    assert report["type_accuracy"] == 1.0
    assert report["priority_accuracy"] == 0.5
    assert report["all_fields_accuracy"] == 0.5
