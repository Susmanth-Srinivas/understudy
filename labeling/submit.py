"""Send unlabeled issues to the big model as one batch.

Usage: python -m labeling.submit --source train --limit 100 --cap-usd 0.25
"""

import argparse

import pandas as pd

from labeling import config, store
from labeling.client import get_client
from labeling.schema import LABEL_SCHEMA, PROMPT_VERSION, build_system_prompt, build_user_prompt


def build_request(issue) -> dict:
    """One Batch API request. The custom_id links the answer back to the issue."""
    return {
        "custom_id": str(issue.issue_id),
        "params": {
            "model": config.MODEL,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
            "system": build_system_prompt(),
            "output_config": {
                "effort": config.EFFORT,
                "format": {"type": "json_schema", "schema": LABEL_SCHEMA},
            },
            "messages": [
                {
                    "role": "user",
                    "content": build_user_prompt(issue.repo, issue.title, issue.body),
                }
            ],
        },
    }


def pick_issues(issues: pd.DataFrame, done: pd.DataFrame, limit: int) -> pd.DataFrame:
    """The next issues without a label. A rerun never pays twice for one issue."""
    return issues[~issues["issue_id"].isin(done["issue_id"])].head(limit)


def check_budget(labels: pd.DataFrame, count: int, cap_usd: float) -> None:
    """Stop if this batch would take the total spend over the cap.

    The forecast uses the measured cost per issue of earlier batches. Before
    there is one, only a small sample is allowed.
    """
    if labels.empty:
        if count > config.SAMPLE_SIZE:
            raise SystemExit(f"No cost measured yet. Start with --limit {config.SAMPLE_SIZE}.")
        return
    spent = labels["cost_usd"].sum()
    forecast = spent + labels["cost_usd"].mean() * count
    print(f"Spent so far ${spent:.4f}, forecast after this batch ${forecast:.4f}")
    if forecast > cap_usd:
        raise SystemExit(f"Stopped: the forecast is over the cap of ${cap_usd:.2f}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["train", "eval"], required=True)
    parser.add_argument("--limit", type=int, required=True, help="most issues to send")
    parser.add_argument("--cap-usd", type=float, required=True, help="cap on total label spend")
    args = parser.parse_args()

    client = get_client()
    labels = store.read_labels()
    if store.waiting_batches(labels):
        raise SystemExit("A batch is still waiting. Run python -m labeling.collect first.")

    done = store.usable_labels(labels, args.source)
    issues = pick_issues(store.read_issues(args.source), done, args.limit)
    if issues.empty:
        raise SystemExit("Nothing to do: every issue already has a label.")
    check_budget(labels, len(issues), args.cap_usd)

    requests = [build_request(issue) for issue in issues.itertuples()]
    batch = client.messages.batches.create(requests=requests)
    store.save_batch(
        {
            "batch_id": batch.id,
            "source": args.source,
            "issues": len(issues),
            "model": config.MODEL,
            "effort": config.EFFORT,
            "prompt_version": PROMPT_VERSION,
        }
    )
    print(f"Sent {len(issues)} {args.source} issues as batch {batch.id}")
    print("Next: python -m labeling.collect")


if __name__ == "__main__":
    main()
