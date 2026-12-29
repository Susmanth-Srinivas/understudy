"""Wait for the batches that were sent, then save the labels and what they cost.

Safe to stop and run again: the batch keeps running at Anthropic, and a
batch is only saved once.

Usage: python -m labeling.collect
"""

import os
import time

import anthropic
import pandas as pd

from labeling import config, store
from labeling.client import get_client
from labeling.schema import FIELDS, PROMPT_VERSION, parse_label
from pipeline.dates import write_report

SECONDS_BETWEEN_CHECKS = 30


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * config.INPUT_PRICE + output_tokens * config.OUTPUT_PRICE) / 1_000_000


def result_to_row(result, batch: dict) -> dict:
    """Turn one batch answer into one row of the labels table.

    Answers without a usable label are kept too, because their tokens were
    paid for and have to be part of the labeling cost.
    """
    row = {
        "issue_id": int(result.custom_id),
        "source": batch["source"],
        "status": result.result.type,  # errored, expired or canceled: not billed
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "model": batch["model"],
        "effort": batch["effort"],
        "prompt_version": batch["prompt_version"],
        "batch_id": batch["batch_id"],
    }
    if result.result.type != "succeeded":
        return row

    message = result.result.message
    row["input_tokens"] = message.usage.input_tokens
    row["output_tokens"] = message.usage.output_tokens
    row["cost_usd"] = cost_usd(message.usage.input_tokens, message.usage.output_tokens)
    if message.stop_reason != "end_turn":
        row["status"] = message.stop_reason  # for example refusal or max_tokens
        return row

    # The answer can start with a thinking block, so look for the text block.
    text = next((block.text for block in message.content if block.type == "text"), "")
    try:
        row.update(parse_label(text))
        row["status"] = "ok"
    except ValueError:
        row["status"] = "invalid_json"
    return row


def wait_until_done(client: anthropic.Anthropic, batch_id: str) -> None:
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            return
        print(f"{batch_id}: {batch.request_counts.processing} still processing")
        time.sleep(SECONDS_BETWEEN_CHECKS)


def collect_batch(client: anthropic.Anthropic, batch: dict) -> None:
    wait_until_done(client, batch["batch_id"])
    results = list(client.messages.batches.results(batch["batch_id"]))

    # Keep the raw answers. Anthropic deletes them after 29 days.
    raw_path = os.path.join(config.BATCH_DIR, f"{batch['batch_id']}.results.jsonl")
    with open(raw_path, "w") as f:
        f.writelines(result.to_json(indent=None) + "\n" for result in results)

    store.append_labels([result_to_row(result, batch) for result in results])
    print(f"{batch['batch_id']}: saved {len(results)} answers")


def summarize(labels: pd.DataFrame) -> dict:
    """Totals over every answer paid for so far, plus how the labels are spread."""
    current = labels[labels["prompt_version"] == PROMPT_VERSION]
    ok = current[current["status"] == "ok"]
    report = {
        "answers": len(labels),
        "status": labels["status"].value_counts().to_dict(),
        "input_tokens": int(labels["input_tokens"].sum()),
        "output_tokens": int(labels["output_tokens"].sum()),
        "total_cost_usd": round(labels["cost_usd"].sum(), 6),
        "cost_per_1000_issues_usd": round(labels["cost_usd"].mean() * 1000, 6),
        "not_english": int((~ok["is_english"].astype(bool)).sum()),
    }
    for field in FIELDS:
        report[field] = ok[field].value_counts().to_dict()
    return report


def main() -> None:
    client = get_client()
    batches = store.waiting_batches(store.read_labels())
    if not batches:
        print("No batch is waiting.")
    for batch in batches:
        collect_batch(client, batch)

    labels = store.read_labels()
    if not labels.empty:
        write_report("labeling", summarize(labels))


if __name__ == "__main__":
    main()
