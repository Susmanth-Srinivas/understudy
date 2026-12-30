"""The eval gate. It scores the candidate model and the big model against the
hand labels and makes the candidate the champion only if every check passes.

Usage: python -m gate.check
"""

import hashlib
import json
import os
import random
from collections import Counter

import mlflow

from gate import config
from labeling.schema import FIELDS
from training.config import MLFLOW_URI, REGISTERED_MODEL
from training.train import parse_answer


def read_answer(text: str) -> dict:
    """The small model's answer, or an empty dictionary if it is not a valid label.

    An empty answer matches nothing, so it counts as wrong on every field.
    """
    answer = parse_answer(text)
    valid = all(answer.get(field) in list(choices) for field, choices in FIELDS.items())
    return answer if valid else {}


def accuracy(want: list, got: list) -> float:
    return sum(w == g for w, g in zip(want, got, strict=True)) / len(want)


def balanced_accuracy(want: list, got: list) -> float:
    """The recall of each class in the answer key, averaged.

    Every class counts the same, however rare it is. Always giving the most
    common answer scores 1 / (number of classes) here.
    """
    recalls = []
    for value, count in Counter(want).items():
        found = sum(w == g == value for w, g in zip(want, got, strict=True))
        recalls.append(found / count)
    return sum(recalls) / len(recalls)


METRICS = {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy}


def difference_range(metric, want: list, small: list, big: list) -> list[float]:
    """The 95% range of (small model's score - big model's score).

    A bootstrap: draw the same number of issues at random, with repeats,
    score both models on them, and do that many times. A wide range means
    the answer key is too small to tell the two models apart.
    """
    rng = random.Random(config.SEED)
    size = len(want)
    differences = []
    for _ in range(config.RESAMPLES):
        picks = [rng.randrange(size) for _ in range(size)]
        key = [want[i] for i in picks]
        small_score = metric(key, [small[i] for i in picks])
        big_score = metric(key, [big[i] for i in picks])
        differences.append(small_score - big_score)
    differences.sort()
    low = differences[int(0.025 * config.RESAMPLES)]
    high = differences[int(0.975 * config.RESAMPLES) - 1]
    return [round(low, 4), round(high, 4)]


def score_field(want: list, small: list, big: list, metric_name: str) -> dict:
    """Both models and the "always the most common answer" baseline on one field."""
    baseline = [Counter(want).most_common(1)[0][0]] * len(want)
    scores = {"gate_metric": metric_name}
    for name, metric in METRICS.items():
        scores[name] = {
            "small": round(metric(want, small), 4),
            "big": round(metric(want, big), 4),
            "baseline": round(metric(want, baseline), 4),
        }
    gate = scores[metric_name]
    scores["difference"] = round(gate["small"] - gate["big"], 4)
    scores["difference_95_range"] = difference_range(METRICS[metric_name], want, small, big)
    # How often the small model repeats the big model, right or wrong.
    scores["small_agrees_with_big"] = round(accuracy(big, small), 4)
    return scores


def judge(rows: list[dict], answers: list[dict]) -> dict:
    """Score everything and decide. `answers` are the small model's, in row order."""
    report = {
        "compared": len(rows),
        "valid_json": round(sum(bool(answer) for answer in answers) / len(rows), 4),
        "fields": {},
    }
    checks = {"valid_json": report["valid_json"] >= config.MIN_VALID_JSON}
    for field in FIELDS:
        want = [row["hand"][field] for row in rows]
        small = [answer.get(field) for answer in answers]
        big = [row["big"][field] for row in rows]
        scores = score_field(want, small, big, config.GATE_METRIC[field])
        report["fields"][field] = scores
        gate = scores[scores["gate_metric"]]
        checks[f"{field}_close_to_big_model"] = scores["difference"] >= -config.MARGIN
        checks[f"{field}_beats_baseline"] = gate["small"] > gate["baseline"]

    # Not part of the rule, but the number people ask for first.
    hand = [row["hand"] for row in rows]
    report["all_fields_accuracy"] = {
        "small": round(accuracy(hand, [{f: a.get(f) for f in FIELDS} for a in answers]), 4),
        "big": round(accuracy(hand, [row["big"] for row in rows]), 4),
    }
    report["margin"] = config.MARGIN
    report["min_valid_json"] = config.MIN_VALID_JSON
    report["checks"] = checks
    report["passed"] = all(checks.values())
    return report


def read_rows_and_answers(run_name: str) -> tuple[list[dict], list[dict]]:
    """The holdout rows and the small model's answer for each, in the same order."""
    path = f"{config.GATE_DIR}/{run_name}/predictions.json"
    if not os.path.exists(config.HOLDOUT_FILE):
        raise SystemExit(f"{config.HOLDOUT_FILE} is missing. Run gate.export first.")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing. Run the model on the holdout first.")
    with open(config.HOLDOUT_FILE, "rb") as f:
        holdout = f.read()
    with open(path) as f:
        result = json.load(f)
    if result["holdout_sha256"] != hashlib.sha256(holdout).hexdigest():
        raise SystemExit("The predictions were made on a different holdout file.")
    rows = [json.loads(line) for line in holdout.splitlines()]
    by_issue = {p["issue_id"]: p["answer"] for p in result["predictions"]}
    return rows, [read_answer(by_issue[row["issue_id"]]) for row in rows]


def flatten(report: dict) -> dict:
    """The scores as flat names for MLflow, for example type_accuracy_small."""
    flat = {"valid_json": report["valid_json"], "passed": int(report["passed"])}
    for field, scores in report["fields"].items():
        for name in METRICS:
            for model, value in scores[name].items():
                flat[f"{field}_{name}_{model}"] = value
        flat[f"{field}_difference"] = scores["difference"]
    for model, value in report["all_fields_accuracy"].items():
        flat[f"all_fields_accuracy_{model}"] = value
    return flat


def record(client: mlflow.MlflowClient, version: str, run_name: str, report: dict) -> None:
    """Log the decision in MLflow and move the champion alias if the gate passed."""
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name=f"gate-{run_name}"):
        mlflow.log_params(
            {
                "model_version": version,
                "margin": config.MARGIN,
                "min_valid_json": config.MIN_VALID_JSON,
                "compared": report["compared"],
            }
        )
        mlflow.log_metrics(flatten(report))
        mlflow.log_dict(report, "eval_gate.json")
    result = "passed" if report["passed"] else "failed"
    client.set_model_version_tag(REGISTERED_MODEL, version, "eval_gate", result)
    if report["passed"]:
        # Serving loads whatever "champion" points at. This line is the promotion.
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", version)


def print_table(report: dict) -> None:
    print(f"{'field':<10} {'metric':<18} {'small':>7} {'big':>7} {'baseline':>9}  95% range")
    for field, scores in report["fields"].items():
        gate = scores[scores["gate_metric"]]
        print(
            f"{field:<10} {scores['gate_metric']:<18} {gate['small']:>7.1%} {gate['big']:>7.1%} "
            f"{gate['baseline']:>9.1%}  {scores['difference_95_range']}"
        )
    for name, passed in report["checks"].items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}")


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.MlflowClient()
    # The gate always judges the newest registered version, the candidate.
    candidate = client.get_model_version_by_alias(REGISTERED_MODEL, "candidate")
    run_name = client.get_run(candidate.run_id).info.run_name

    rows, answers = read_rows_and_answers(run_name)
    report = {"model_version": candidate.version, "run": run_name} | judge(rows, answers)
    os.makedirs(os.path.dirname(config.REPORT_FILE), exist_ok=True)
    with open(config.REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    record(client, candidate.version, run_name, report)

    print_table(report)
    if not report["passed"]:
        # A failed gate ends with an error, so a script or CI job stops here.
        raise SystemExit(f"Gate failed. Version {candidate.version} stays a candidate.")
    print(f"Gate passed. Version {candidate.version} of {REGISTERED_MODEL} is now the champion.")


if __name__ == "__main__":
    main()
