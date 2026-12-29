"""Read and write the labeling tables and files."""

import json
import os

import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from labeling import config
from labeling.schema import PROMPT_VERSION

LABEL_COLUMNS = pa.schema(
    [
        ("issue_id", pa.int64()),
        ("source", pa.string()),  # train or eval
        ("status", pa.string()),  # ok, or the reason there is no label
        ("type", pa.string()),
        ("priority", pa.string()),
        ("component", pa.string()),
        ("is_english", pa.bool_()),
        ("input_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("cost_usd", pa.float64()),
        ("model", pa.string()),
        ("effort", pa.string()),
        ("prompt_version", pa.string()),
        ("batch_id", pa.string()),
    ]
)


def read_issues(source: str) -> pd.DataFrame:
    """The issues of one table, in the same shuffled order every time."""
    table = DeltaTable(config.ISSUE_TABLES[source]).to_pandas(engine="datafusion")
    issues = table[["issue_id", "repo", "title", "body"]]
    issues = issues.sort_values("issue_id")
    return issues.sample(frac=1, random_state=config.SAMPLE_SEED).reset_index(drop=True)


def read_labels() -> pd.DataFrame:
    """Every answer from the big model so far, from all prompt versions."""
    if not DeltaTable.is_deltatable(config.LABELS_TABLE):
        return LABEL_COLUMNS.empty_table().to_pandas()
    return DeltaTable(config.LABELS_TABLE).to_pandas(engine="datafusion")


def usable_labels(labels: pd.DataFrame, source: str) -> pd.DataFrame:
    """Valid labels for one table from the current prompt, one row per issue."""
    current = (labels["prompt_version"] == PROMPT_VERSION) & (labels["model"] == config.MODEL)
    usable = labels[current & (labels["source"] == source) & (labels["status"] == "ok")]
    return usable.drop_duplicates("issue_id")


def append_labels(rows: list[dict]) -> None:
    write_deltalake(
        config.LABELS_TABLE, pa.Table.from_pylist(rows, schema=LABEL_COLUMNS), mode="append"
    )


def save_batch(batch: dict) -> None:
    os.makedirs(config.BATCH_DIR, exist_ok=True)
    with open(os.path.join(config.BATCH_DIR, f"{batch['batch_id']}.json"), "w") as f:
        json.dump(batch, f, indent=2)


def waiting_batches(labels: pd.DataFrame) -> list[dict]:
    """Batches that were sent but whose answers are not in the labels table yet."""
    if not os.path.isdir(config.BATCH_DIR):
        return []
    collected = set(labels["batch_id"])
    batches = []
    for name in sorted(os.listdir(config.BATCH_DIR)):
        if name.endswith(".json"):
            with open(os.path.join(config.BATCH_DIR, name)) as f:
                batch = json.load(f)
            if batch["batch_id"] not in collected:
                batches.append(batch)
    return batches


def read_hand_labels() -> dict[int, dict]:
    """The answer key as {issue_id: label}. The last line for an issue wins."""
    if not os.path.exists(config.HAND_LABELS_FILE):
        return {}
    with open(config.HAND_LABELS_FILE) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {row["issue_id"]: row for row in rows}


def save_hand_label(row: dict) -> None:
    """Add one line. Appending means a crash can never lose earlier answers."""
    os.makedirs(os.path.dirname(config.HAND_LABELS_FILE) or ".", exist_ok=True)
    with open(config.HAND_LABELS_FILE, "a") as f:
        f.write(json.dumps(row) + "\n")
