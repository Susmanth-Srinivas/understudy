"""Get the small model's answers for the holdout issues, on a free Colab T4.

Like training/train.py this file runs there on its own. It imports that file
(the notebook downloads both), so the model is loaded and asked in exactly
the same way as during training.

It reads holdout.jsonl and the adapter folder and writes predictions.json.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import train

HOLDOUT_FILE = Path(os.environ.get("HOLDOUT_FILE", "holdout.jsonl"))
ADAPTER_DIR = Path(os.environ.get("ADAPTER_DIR", "run/adapter"))
OUTPUT_FILE = Path(os.environ.get("OUTPUT_FILE", "predictions.json"))


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    holdout = HOLDOUT_FILE.read_bytes()
    rows = [json.loads(line) for line in holdout.splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(train.SETTINGS["base_model"])
    model = PeftModel.from_pretrained(train.load_model(), str(ADAPTER_DIR))

    started = time.time()
    answers = train.predict(model, tokenizer, rows)
    seconds = time.time() - started

    result = {
        "base_model": train.SETTINGS["base_model"],
        # The gate refuses predictions that were made on another holdout file.
        "holdout_sha256": hashlib.sha256(holdout).hexdigest(),
        "rows": len(rows),
        "predict_seconds": seconds,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
        "predictions": [
            {"issue_id": row["issue_id"], "answer": answer}
            for row, answer in zip(rows, answers, strict=True)
        ],
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(result, indent=2))
    print(f"{len(rows)} answers in {seconds:.0f} seconds, saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
