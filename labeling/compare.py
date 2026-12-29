"""Score the big model against the hand checked answer key.

Usage: python -m labeling.compare
"""

import pandas as pd

from labeling import store
from labeling.schema import FIELDS
from pipeline.dates import write_report


def score(hand: pd.DataFrame, model: pd.DataFrame) -> dict:
    """Share of issues where the model picked the same value as the person."""
    english = hand[hand["is_english"]]
    both = english.merge(model, on="issue_id", suffixes=("_hand", "_model"))
    report = {
        "hand_labeled": len(hand),
        "hand_marked_not_english": len(hand) - len(english),
        "compared": len(both),
    }
    if both.empty:
        return report

    all_match = pd.Series(True, index=both.index)
    for field in FIELDS:
        match = both[f"{field}_hand"] == both[f"{field}_model"]
        report[f"{field}_accuracy"] = round(match.mean(), 4)
        all_match &= match
    report["all_fields_accuracy"] = round(all_match.mean(), 4)
    return report


def main() -> None:
    hand = pd.DataFrame(store.read_hand_labels().values())
    if hand.empty:
        raise SystemExit("No hand labels yet. Open the hand check page first.")
    model = store.usable_labels(store.read_labels(), "eval")
    write_report("labeling_compare", score(hand, model))


if __name__ == "__main__":
    main()
