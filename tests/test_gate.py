import json

import mlflow
import pandas as pd
import pytest

from gate import check, config, export
from training.config import REGISTERED_MODEL

LABEL = {"type": "bug", "priority": "medium", "component": "ui"}


def holdout_rows(count, big=LABEL):
    return [{"issue_id": i, "hand": LABEL, "big": big} for i in range(count)]


def test_export_keeps_english_hand_labeled_issues_with_both_labels():
    issues = pd.DataFrame({"issue_id": [1, 2, 3, 4], "repo": "a/b", "title": "t", "body": "text"})
    hand = {
        1: LABEL | {"is_english": True},
        2: LABEL | {"is_english": False},
        4: LABEL | {"is_english": True},
    }
    big = pd.DataFrame([LABEL | {"issue_id": i, "type": "task"} for i in (1, 2, 3)])
    rows = export.build_rows(issues, hand, big)
    assert [row["issue_id"] for row in rows] == [1]
    assert rows[0]["hand"] == LABEL
    assert rows[0]["big"] == LABEL | {"type": "task"}
    assert "text" in rows[0]["prompt"][1]["content"]


def test_answer_with_an_unknown_value_is_not_valid():
    assert check.read_answer(json.dumps(LABEL)) == LABEL
    assert check.read_answer(json.dumps(LABEL | {"priority": "urgent"})) == {}
    assert check.read_answer(json.dumps({"type": "bug"})) == {}
    assert check.read_answer("it is a bug") == {}


def test_balanced_accuracy_does_not_reward_always_the_common_answer():
    want = ["medium"] * 8 + ["high", "low"]
    always_medium = ["medium"] * 10
    assert check.accuracy(want, always_medium) == 0.8
    assert check.balanced_accuracy(want, always_medium) == pytest.approx(1 / 3)
    assert check.balanced_accuracy(want, want) == 1


def test_difference_range_is_zero_when_both_models_answer_the_same():
    want = ["bug", "task"] * 10
    answers = ["bug"] * 20
    assert check.difference_range(check.accuracy, want, answers, answers) == [0, 0]


def test_gate_passes_a_model_as_good_as_the_big_one():
    rows = holdout_rows(18) + [
        {"issue_id": 18, "hand": LABEL | {"priority": "high", "type": "task"}, "big": LABEL},
        {"issue_id": 19, "hand": LABEL | {"priority": "low", "component": "docs"}, "big": LABEL},
    ]
    report = check.judge(rows, [row["hand"] for row in rows])
    assert report["passed"]
    assert report["fields"]["priority"]["balanced_accuracy"]["small"] == 1
    assert report["fields"]["priority"]["balanced_accuracy"]["baseline"] == pytest.approx(0.3333)
    assert report["fields"]["type"]["difference"] == 0.05
    assert report["all_fields_accuracy"] == {"small": 1.0, "big": 0.9}


def test_gate_fails_a_model_that_is_worse_on_one_field():
    rows = holdout_rows(20)
    answers = [LABEL] * 18 + [LABEL | {"component": "docs"}] * 2
    report = check.judge(rows, answers)
    assert not report["passed"]
    failed = [name for name, passed in report["checks"].items() if not passed]
    # Everyone has the same label here, so nothing can beat the baseline either.
    assert "component_close_to_big_model" in failed
    assert "type_close_to_big_model" not in failed


def test_gate_fails_on_broken_answers():
    report = check.judge(holdout_rows(20), [LABEL] * 19 + [{}])
    assert report["valid_json"] == 0.95
    assert not report["checks"]["valid_json"]


def test_always_the_common_answer_does_not_pass():
    rare = [("high", "task", "docs"), ("low", "feature", "api")]
    rows = holdout_rows(16) + [
        {"issue_id": 16 + i, "hand": dict(zip(("priority", "type", "component"), values))}
        for i, values in enumerate(rare * 2)
    ]
    for row in rows:
        row["big"] = row["hand"]
    report = check.judge(rows, [LABEL] * 20)
    assert not report["checks"]["priority_beats_baseline"]
    assert not report["checks"]["type_beats_baseline"]
    assert not report["passed"]


def write_gate_files(folder, rows, answers):
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (folder / "holdout.jsonl").write_text(text)
    (folder / "run-1").mkdir()
    predictions = {
        "holdout_sha256": export.file_hash(str(folder / "holdout.jsonl")),
        "predictions": [
            {"issue_id": row["issue_id"], "answer": answer}
            for row, answer in zip(rows, answers, strict=True)
        ],
    }
    (folder / "run-1" / "predictions.json").write_text(json.dumps(predictions))


def test_predictions_for_another_holdout_file_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GATE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "HOLDOUT_FILE", str(tmp_path / "holdout.jsonl"))
    rows = holdout_rows(2)
    write_gate_files(tmp_path, rows, [json.dumps(LABEL), "broken"])
    assert check.read_rows_and_answers("run-1")[1] == [LABEL, {}]

    (tmp_path / "holdout.jsonl").write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(SystemExit, match="different holdout"):
        check.read_rows_and_answers("run-1")


@pytest.fixture
def candidate(tmp_path):
    """A registry with one model version that has the candidate alias."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.create_experiment(config.EXPERIMENT, artifact_location=(tmp_path / "files").as_uri())
    client = mlflow.MlflowClient()
    client.create_registered_model(REGISTERED_MODEL)
    version = client.create_model_version(REGISTERED_MODEL, source="file:///adapter").version
    client.set_registered_model_alias(REGISTERED_MODEL, "candidate", version)
    return client, version


def test_passed_gate_makes_the_candidate_the_champion(candidate):
    client, version = candidate
    rows = holdout_rows(20)
    check.record(client, version, "run-1", check.judge(rows, [LABEL] * 20) | {"passed": True})
    champion = client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
    assert champion.version == version
    assert champion.tags["eval_gate"] == "passed"


def test_failed_gate_leaves_the_champion_alone(candidate):
    client, version = candidate
    check.record(client, version, "run-1", check.judge(holdout_rows(20), [{}] * 20))
    assert client.get_model_version(REGISTERED_MODEL, version).tags["eval_gate"] == "failed"
    with pytest.raises(mlflow.MlflowException):
        client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
