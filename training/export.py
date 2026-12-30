"""Join the train pool with the big model's labels and write the training files.

Only the train pool is read. The hand checked holdout is never touched here.

Usage: python -m training.export
"""

import hashlib
import json
import os

import pandas as pd

from labeling import store
from labeling.schema import FIELDS
from pipeline.dates import write_report
from training import config
from training.prompt import build_answer, build_messages


def is_validation_repo(repo: str) -> bool:
    """Decide by repo, so issues from one repo are never on both sides."""
    number = int(hashlib.sha256(repo.encode()).hexdigest(), 16)
    return number % config.VALIDATION_SHARE == 0


def join_labels(issues: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Issues with their labels, without the ones that are not in English."""
    english = labels[labels["is_english"].astype(bool)]
    return issues.merge(english[["issue_id", *FIELDS]], on="issue_id")


def to_example(row: dict) -> dict:
    return {
        "issue_id": row["issue_id"],
        "prompt": build_messages(row["repo"], row["title"], row["body"]),
        "completion": [{"role": "assistant", "content": build_answer(row)}],
    }


def write_examples(name: str, rows: pd.DataFrame) -> dict:
    """Write one JSONL file. Returns its row counts and hash for the report."""
    text = "".join(json.dumps(to_example(row)) + "\n" for row in rows.to_dict("records"))
    with open(f"{config.DATASET_DIR}/{name}.jsonl", "w") as f:
        f.write(text)
    report = {"rows": len(rows), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    for field in FIELDS:
        report[field] = rows[field].value_counts().to_dict()
    return report


def main() -> None:
    labels = store.usable_labels(store.read_labels(), "train")
    if labels.empty:
        raise SystemExit("No labels found. Run the labeling step first.")
    rows = join_labels(store.read_issues("train"), labels)
    in_validation = rows["repo"].map(is_validation_repo)

    os.makedirs(config.DATASET_DIR, exist_ok=True)
    report = {
        "labeled": len(labels),
        "not_english": len(labels) - len(rows),
        "train": write_examples("train", rows[~in_validation]),
        "validation": write_examples("validation", rows[in_validation]),
    }
    # This copy travels with the data, so a run can always be traced back to it.
    with open(f"{config.DATASET_DIR}/dataset.json", "w") as f:
        json.dump(report, f, indent=2)
    write_report("training_export", report)


if __name__ == "__main__":
    main()
