"""Settings for the eval gate. The rule was fixed before any score was seen."""

import os

# The holdout file sent to the GPU, and the predictions that come back.
GATE_DIR = os.environ.get("UNDERSTUDY_GATE_DIR", "data/gate")
HOLDOUT_FILE = f"{GATE_DIR}/holdout.jsonl"
REPORT_FILE = os.environ.get("UNDERSTUDY_REPORT_DIR", "data/reports") + "/eval_gate.json"

# How each field is scored. Priority uses balanced accuracy, because 88% of
# the hand labels are "medium" and plain accuracy rewards always saying medium.
GATE_METRIC = {"type": "accuracy", "priority": "balanced_accuracy", "component": "accuracy"}

# The small model may score at most this much below the big model on a field.
MARGIN = 0.05

# At least this share of the answers must be JSON with allowed values.
MIN_VALID_JSON = 0.99

# For the 95% range of the difference between the two models.
RESAMPLES = 2000
SEED = 42

EXPERIMENT = "understudy-eval-gate"
