"""All settings for the data pipeline in one place.

Paths come from environment variables so the same code can write to a local
folder (default) or to cloud storage such as gs://bucket/lake for the demo.
"""

import os

# Where GH Archive hourly files are downloaded to. Always a local folder.
RAW_DIR = os.environ.get("UNDERSTUDY_RAW_DIR", "data/raw")

# Where the Delta tables live. Local folder by default, can be a gs:// path.
LAKE_PATH = os.environ.get("UNDERSTUDY_LAKE_PATH", "data/lake")

# Where each job writes its small JSON report with row counts.
REPORT_DIR = os.environ.get("UNDERSTUDY_REPORT_DIR", "data/reports")

# GH Archive's public Google Cloud Storage bucket. It holds the same hourly
# files as https://data.gharchive.org, but that site answers 403 to plain
# Python downloads, while the bucket does not.
GHARCHIVE_URL = os.environ.get("GHARCHIVE_URL", "https://storage.googleapis.com/data.gharchive.org")

BRONZE_TABLE = f"{LAKE_PATH}/bronze/issue_events"
SILVER_TABLE = f"{LAKE_PATH}/silver/issues"
EVAL_TABLE = f"{LAKE_PATH}/gold/eval_holdout"
TRAIN_TABLE = f"{LAKE_PATH}/gold/train_pool"

# Cleaning rules used by the silver job and checked again by the quality job.
MIN_BODY_CHARS = 50
MAX_BODY_CHARS = 4000
MIN_ASCII_RATIO = 0.9
MAX_ISSUES_PER_REPO = 3

# Gold split sizes.
TOTAL_ISSUES = 10_000
EVAL_ISSUES = 300
SPLIT_SEED = 42
