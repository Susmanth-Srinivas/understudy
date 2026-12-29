"""Send the data and the training script to Kaggle, and bring the result back.

Usage:
  python -m training.kaggle_job upload
  python -m training.kaggle_job start --smoke-test
  python -m training.kaggle_job start
  python -m training.kaggle_job fetch --run run-1
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import requests

from training import config

UPLOAD_DIR = Path(config.TRAINING_DIR) / "kaggle_dataset"
KERNEL_DIR = Path(config.TRAINING_DIR) / "kaggle_kernel"
SECONDS_BETWEEN_CHECKS = 10
MAX_CHECKS = 30


def get_api():
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("KAGGLE_API_TOKEN is not set. Put it in the .env file.")
    # Imported here because the kaggle package looks for the token on import.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def write_metadata(folder: Path, name: str, metadata: dict) -> None:
    (folder / name).write_text(json.dumps(metadata, indent=2))


def wait_until_ready(api, dataset_id: str) -> None:
    for _ in range(MAX_CHECKS):
        try:
            status = str(api.dataset_status(dataset_id)).lower()
        except requests.HTTPError as error:
            # Kaggle can answer 403 or 404 until a new dataset shows up.
            if error.response.status_code not in (403, 404):
                raise
            status = "not visible yet"
        if status == "ready":
            return
        if status == "failed":
            raise SystemExit("Kaggle could not process the dataset.")
        print(f"Waiting for Kaggle ({status})")
        time.sleep(SECONDS_BETWEEN_CHECKS)
    raise SystemExit(f"Still not ready. Look at https://www.kaggle.com/datasets/{dataset_id}")


def upload(api, user: str) -> None:
    """Create the private dataset, or add a new version if it already exists."""
    if not Path(config.DATASET_DIR, "train.jsonl").exists():
        raise SystemExit("No training files yet. Run python -m training.export first.")
    shutil.copytree(config.DATASET_DIR, UPLOAD_DIR, dirs_exist_ok=True)
    dataset_id = f"{user}/{config.KAGGLE_DATASET}"
    metadata = {
        "title": "Understudy training data",
        "id": dataset_id,
        "licenses": [{"name": "other"}],
    }
    write_metadata(UPLOAD_DIR, "dataset-metadata.json", metadata)

    mine = api.dataset_list(mine=True) or []
    if any(dataset.ref == dataset_id for dataset in mine):
        response = api.dataset_create_version(str(UPLOAD_DIR), "New export", quiet=True)
    else:
        response = api.dataset_create_new(str(UPLOAD_DIR), public=False, quiet=True)
    if response.error:
        raise SystemExit(f"Kaggle refused the dataset: {response.error}")

    wait_until_ready(api, dataset_id)
    print(f"Uploaded: https://www.kaggle.com/datasets/{dataset_id}")


def write_kernel(user: str, smoke_test: bool) -> None:
    """A Kaggle script is one file plus a file that says how to run it."""
    code = Path(__file__).with_name("train.py").read_text()
    if smoke_test:
        # Kaggle scripts take no arguments, so the switch goes into the code.
        code = 'import os\n\nos.environ["SMOKE_TEST"] = "1"\n' + code
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / "train.py").write_text(code)
    metadata = {
        "id": f"{user}/{config.KAGGLE_KERNEL}",
        "title": config.KAGGLE_KERNEL,
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",  # to download the base model
        "machine_shape": config.KAGGLE_GPU,
        "dataset_sources": [f"{user}/{config.KAGGLE_DATASET}"],
    }
    write_metadata(KERNEL_DIR, "kernel-metadata.json", metadata)


def start(api, user: str, smoke_test: bool) -> None:
    write_kernel(user, smoke_test)
    response = api.kernels_push(str(KERNEL_DIR))
    if response.error:
        raise SystemExit(f"Kaggle refused the job: {response.error}")
    if response.invalid_dataset_sources:
        raise SystemExit(f"Kaggle cannot find the data: {response.invalid_dataset_sources}")
    print(f"Started version {response.version_number}. Watch it here: {response.url}")


def fetch(api, user: str, run: str) -> None:
    kernel = f"{user}/{config.KAGGLE_KERNEL}"
    response = api.kernels_status(kernel)
    status = str(response.status).lower()
    print(f"Status on Kaggle: {status}")
    if "complete" not in status and "error" not in status:
        return
    folder = Path(config.RUNS_DIR) / run
    if folder.exists():
        raise SystemExit(f"{folder} already exists. Pick another name.")
    api.kernels_output(kernel, str(folder))
    print(f"Saved to {folder}")
    if "error" in status:
        raise SystemExit(f"The job failed. The reason is at the end of {folder}/*.log")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("upload")
    commands.add_parser("start").add_argument("--smoke-test", action="store_true")
    commands.add_parser("fetch").add_argument("--run", required=True, help="name for the folder")
    args = parser.parse_args()

    api = get_api()
    user = api.get_config_value("username")
    if args.command == "upload":
        upload(api, user)
    elif args.command == "start":
        start(api, user, args.smoke_test)
    else:
        fetch(api, user, args.run)


if __name__ == "__main__":
    main()
