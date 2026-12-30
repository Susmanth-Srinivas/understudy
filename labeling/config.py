"""Settings for labeling and hand checking."""

import os

from pipeline.config import EVAL_TABLE, LAKE_PATH, TRAIN_TABLE

ISSUE_TABLES = {"train": TRAIN_TABLE, "eval": EVAL_TABLE}

# One row per answer from the big model, with its tokens and cost.
LABELS_TABLE = f"{LAKE_PATH}/gold/llm_labels"

# One small JSON file per batch sent, and the raw answers. Always local.
BATCH_DIR = os.environ.get("UNDERSTUDY_BATCH_DIR", "data/label_batches")

# The hand checked answer key. This one is committed to git.
HAND_LABELS_FILE = os.environ.get("UNDERSTUDY_HAND_LABELS", "eval/hand_labels.jsonl")

# How many of the 300 holdout issues are checked by hand. It was 150 at first.
# The eval gate showed that 150 hold too few high and low priority issues to
# compare two models, so the other 150 were labeled as well.
HAND_CHECK_ISSUES = 300

MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_OUTPUT_TOKENS = 2000  # the model's thinking counts toward this too

# Batch API prices in USD per million tokens, half the normal price.
# From https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-29.
INPUT_PRICE = 0.05
OUTPUT_PRICE = 0.25

# Until a first sample has been measured, no batch may be larger than this.
SAMPLE_SIZE = 100
SAMPLE_SEED = 42
