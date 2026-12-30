"""Settings for building the training set, running on Kaggle and tracking."""

import os

# Training files, runs and the Kaggle upload folders. Never committed.
TRAINING_DIR = os.environ.get("UNDERSTUDY_TRAINING_DIR", "data/training")
DATASET_DIR = f"{TRAINING_DIR}/dataset"
RUNS_DIR = f"{TRAINING_DIR}/runs"

# One in ten repos goes to validation instead of training.
VALIDATION_SHARE = 10

# Names on Kaggle. Both are private.
KAGGLE_DATASET = "understudy-training-data"
KAGGLE_KERNEL = "understudy-train"
KAGGLE_GPU = "NvidiaTeslaT4"

# Names in MLflow.
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
EXPERIMENT = "understudy-fine-tuning"
REGISTERED_MODEL = "issue-triage"
