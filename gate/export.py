"""Write the holdout issues that have a hand label, ready for the small model.

Each line holds the prompt, the person's label and the big model's label, so
the gate can score both models on exactly the same issues.

Usage: python -m gate.export
"""

import hashlib
import json
import os

import pandas as pd

from gate import config
from labeling import store
from labeling.schema import FIELDS
from pipeline.dates import write_report
from training.prompt import build_messages


def build_rows(issues: pd.DataFrame, hand: dict[int, dict], big: pd.DataFrame) -> list[dict]:
    """One row per issue that the person marked as English and the big model labeled."""
    big_labels = {row["issue_id"]: row for row in big.to_dict("records")}
    rows = []
    for issue in issues.to_dict("records"):
        issue_id = issue["issue_id"]
        if issue_id not in hand or not hand[issue_id]["is_english"] or issue_id not in big_labels:
            continue
        rows.append(
            {
                "issue_id": issue_id,
                # The same prompt the small model was trained with.
                "prompt": build_messages(issue["repo"], issue["title"], issue["body"]),
                "hand": {field: hand[issue_id][field] for field in FIELDS},
                "big": {field: big_labels[issue_id][field] for field in FIELDS},
            }
        )
    return rows


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> None:
    hand = store.read_hand_labels()
    if not hand:
        raise SystemExit("No hand labels found in eval/hand_labels.jsonl.")
    big = store.usable_labels(store.read_labels(), "eval")
    rows = build_rows(store.read_issues("eval"), hand, big)

    os.makedirs(config.GATE_DIR, exist_ok=True)
    with open(config.HOLDOUT_FILE, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    report = {
        "hand_labeled": len(hand),
        "hand_marked_not_english": sum(not label["is_english"] for label in hand.values()),
        "rows": len(rows),
        "sha256": file_hash(config.HOLDOUT_FILE),
    }
    write_report("gate_export", report)


if __name__ == "__main__":
    main()
