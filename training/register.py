"""Log a finished Kaggle run in MLflow and register its adapter.

Usage: python -m training.register --run run-1
"""

import argparse
import json
from pathlib import Path

import mlflow

from training import config


def read_json(folder: Path, name: str):
    path = folder / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Did the Kaggle run finish?")
    return json.loads(path.read_text())


def flatten(metrics: dict) -> dict:
    """{"after": {"type_accuracy": 1}} becomes {"after_type_accuracy": 1}."""
    flat = {}
    for name, value in metrics.items():
        if isinstance(value, dict):
            flat |= {f"{name}_{key}": number for key, number in value.items()}
        else:
            flat[name] = value
    return flat


def log_history(history: list[dict]) -> None:
    """The loss curves, one point per logging step."""
    for entry in history:
        for name in ("loss", "eval_loss", "learning_rate"):
            if name in entry:
                mlflow.log_metric(name, entry[name], step=entry["step"])


def register(folder: Path, run_name: str) -> str:
    """Returns the new version number in the registry."""
    params = read_json(folder, "params.json")
    if params["smoke_test"]:
        raise SystemExit("This is a smoke test. Its numbers mean nothing, so it is not logged.")
    metrics = read_json(folder, "metrics.json")
    dataset = read_json(folder, "dataset.json")
    history = read_json(folder, "history.json")
    if not (folder / "adapter" / "adapter_model.safetensors").exists():
        raise SystemExit("The adapter is missing from the run folder.")

    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_param("train_sha256", dataset["train"]["sha256"])
        mlflow.log_param("validation_sha256", dataset["validation"]["sha256"])
        log_history(history)
        mlflow.log_metrics(flatten(metrics))
        mlflow.log_artifacts(str(folder))

    client = mlflow.MlflowClient()
    if not client.search_registered_models(f"name = '{config.REGISTERED_MODEL}'"):
        client.create_registered_model(config.REGISTERED_MODEL)
    version = client.create_model_version(
        config.REGISTERED_MODEL,
        source=f"{run.info.artifact_uri}/adapter",
        run_id=run.info.run_id,
        tags={"base_model": params["base_model"]},
    )
    # "candidate" means trained but not proven. The eval gate decides later
    # which version gets the "champion" alias, and serving only loads that one.
    client.set_registered_model_alias(config.REGISTERED_MODEL, "candidate", version.version)
    return version.version


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="folder name used with fetch")
    args = parser.parse_args()

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    # Kaggle keeps the "run" folder that train.py wrote inside its output.
    version = register(Path(config.RUNS_DIR) / args.run / "run", args.run)
    print(f"Registered {config.REGISTERED_MODEL} version {version} as candidate")


if __name__ == "__main__":
    main()
