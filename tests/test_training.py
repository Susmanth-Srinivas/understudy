import json

import mlflow
import pandas as pd
import pytest
import requests

from labeling.schema import FIELDS
from training import config, export, kaggle_job, register, train

LABEL = {"type": "bug", "priority": "low", "component": "ui"}


def label_rows(count, **changes):
    return pd.DataFrame(
        [LABEL | {"issue_id": i, "is_english": True} | changes for i in range(count)]
    )


def test_issues_not_in_english_are_dropped():
    issues = pd.DataFrame({"issue_id": [0, 1], "repo": "a/b", "title": "t", "body": "text"})
    labels = label_rows(2)
    labels.loc[1, "is_english"] = False
    assert export.join_labels(issues, labels)["issue_id"].tolist() == [0]


def test_about_one_in_ten_repos_goes_to_validation():
    chosen = [export.is_validation_repo(f"owner/repo-{i}") for i in range(2000)]
    assert 150 < sum(chosen) < 250
    assert chosen[0] == export.is_validation_repo("owner/repo-0")


def test_example_answer_is_the_label_and_nothing_else():
    row = LABEL | {"issue_id": 1, "repo": "a/b", "title": "Crash", "body": "It crashes"}
    example = export.to_example(row)
    assert json.loads(example["completion"][0]["content"]) == LABEL
    assert "It crashes" in example["prompt"][1]["content"]


def test_score_counts_a_broken_answer_as_wrong():
    expected = [LABEL, LABEL | {"type": "task"}]
    answers = [train.parse_answer(json.dumps(LABEL)), train.parse_answer("bug, I think")]
    metrics = train.score(expected, answers)
    assert metrics["valid_json"] == 0.5
    assert metrics["type_accuracy"] == 0.5
    assert (metrics["type_recall_bug"], metrics["type_recall_task"]) == (1, 0)
    assert metrics["all_fields_accuracy"] == 0.5


def test_json_in_a_code_block_still_counts():
    assert train.parse_answer(f"```json\n{json.dumps(LABEL, indent=2)}\n```") == LABEL


def test_majority_answer_uses_the_most_common_values():
    labels = [LABEL, LABEL, LABEL | {"type": "task"}]
    rows = [{"completion": [{"content": json.dumps(label)}]} for label in labels]
    assert train.majority_answer(rows) == LABEL
    assert set(LABEL) == set(FIELDS)


def test_kaggle_job_is_private_and_runs_on_a_t4(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_job, "KERNEL_DIR", tmp_path)
    kaggle_job.write_kernel("someone", smoke_test=True)
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert metadata["is_private"] == "true"
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    code = (tmp_path / "train.py").read_text()
    compile(code, "train.py", "exec")
    assert 'os.environ["SMOKE_TEST"] = "1"' in code


class SlowKaggle:
    """Refuses the first status check, like Kaggle does for a new dataset."""

    def __init__(self, status_code):
        self.status_code = status_code
        self.checks = 0

    def dataset_status(self, dataset_id):
        self.checks += 1
        if self.checks == 1:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(response=response)
        return "ready"


def test_upload_waits_until_a_new_dataset_is_visible(monkeypatch):
    monkeypatch.setattr(kaggle_job, "SECONDS_BETWEEN_CHECKS", 0)
    api = SlowKaggle(403)
    kaggle_job.wait_until_ready(api, "someone/data")
    assert api.checks == 2
    with pytest.raises(requests.HTTPError):
        kaggle_job.wait_until_ready(SlowKaggle(500), "someone/data")


def write_run(folder, smoke_test):
    (folder / "adapter").mkdir()
    (folder / "adapter" / "adapter_model.safetensors").write_text("weights")
    files = {
        "params": {"smoke_test": smoke_test, "base_model": "small"},
        "metrics": {"after": {"type_accuracy": 0.5}, "train_seconds": 9},
        "dataset": {"train": {"sha256": "a"}, "validation": {"sha256": "b"}},
        "history": [{"loss": 2.0, "step": 1}, {"loss": 1.0, "step": 2}],
    }
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content))


def test_run_is_logged_and_registered_as_candidate(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    write_run(folder, smoke_test=False)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.create_experiment(config.EXPERIMENT, artifact_location=(tmp_path / "files").as_uri())

    version = register.register(folder, "run-1")
    client = mlflow.MlflowClient()
    model = client.get_model_version_by_alias(config.REGISTERED_MODEL, "candidate")
    assert model.version == version
    run = client.get_run(model.run_id)
    assert run.info.run_name == "run-1"
    assert run.data.metrics["after_type_accuracy"] == 0.5


def test_smoke_test_is_never_registered(tmp_path):
    write_run(tmp_path, smoke_test=True)
    with pytest.raises(SystemExit, match="smoke test"):
        register.register(tmp_path, "run-1")
