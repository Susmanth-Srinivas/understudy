"""QLoRA fine tuning on one free T4, on Kaggle or Google Colab.

This file runs there on its own, so it does not import anything from the
repo. It only knows about prompts and JSON answers, not about issues.

It reads train.jsonl and validation.jsonl and writes a folder with the adapter,
the settings, the loss history, the predictions and the metrics.

The GPU libraries are imported inside the functions that use them, because
main() has to install them first.
"""

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
INPUT_DIR = Path("/kaggle/input" if ON_KAGGLE else os.environ.get("INPUT_DIR", "."))
OUTPUT_DIR = Path("/kaggle/working/run" if ON_KAGGLE else os.environ.get("OUTPUT_DIR", "run"))

# Half finished training is kept here. On Colab this is a Google Drive folder,
# so a lost session can continue instead of starting over.
CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", "/tmp/checkpoints"))

# A smoke test does everything on a handful of rows. It takes minutes and
# catches setup problems before hours of GPU time are spent.
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"

PACKAGES = [
    "transformers==5.27.1",
    "trl==1.20.0",
    "peft==0.22.0",
    "bitsandbytes==0.51.0",
    "accelerate==1.16.0",
]

SETTINGS = {
    "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "learning_rate": 2e-4,
    "epochs": 2,
    "batch_size": 4,
    "gradient_accumulation": 4,  # the model learns from 4 x 4 = 16 issues per step
    "seed": 42,
}
MAX_ANSWER_TOKENS = 60
PREDICT_BATCH_SIZE = 16


def read_jsonl(name: str) -> list[dict]:
    # Kaggle decides the exact folder below /kaggle/input, so search for the file.
    path = next(INPUT_DIR.rglob(name))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return rows[:32] if SMOKE_TEST else rows


def load_model():
    """The base model with its weights squeezed to 4 bits (the Q in QLoRA)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # a T4 has no fast bfloat16
    )
    return AutoModelForCausalLM.from_pretrained(
        SETTINGS["base_model"], quantization_config=quantization, dtype=torch.float16
    )


def predict(model, tokenizer, rows: list[dict]) -> list[str]:
    """The model's answer for each row. No sampling, so a rerun gives the same."""
    import torch

    model.eval()
    tokenizer.padding_side = "left"  # generation continues from the right end
    answers = []
    for start in range(0, len(rows), PREDICT_BATCH_SIZE):
        batch = [row["prompt"] for row in rows[start : start + PREDICT_BATCH_SIZE]]
        inputs = tokenizer.apply_chat_template(
            batch, add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False)
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        answers += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return answers


def expected_answers(rows: list[dict]) -> list[dict]:
    return [json.loads(row["completion"][0]["content"]) for row in rows]


def parse_answer(text: str) -> dict:
    """The answer as a dictionary, or an empty one if it is not a JSON object.

    The untrained model often puts its JSON in a Markdown code block. That is
    removed first, so its score is about the labels and not the formatting.
    """
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        answer = json.loads(text)
    except ValueError:
        return {}
    return answer if isinstance(answer, dict) else {}


def score(expected: list[dict], answers: list[dict]) -> dict:
    """How often the answers agree with the big model's labels."""
    total = len(expected)
    metrics = {"valid_json": sum(bool(answer) for answer in answers) / total}
    pairs = list(zip(expected, answers, strict=True))
    all_right = [all(got.get(field) == want[field] for field in want) for want, got in pairs]
    for field in expected[0]:
        right = [want[field] for want, got in pairs if got.get(field) == want[field]]
        metrics[f"{field}_accuracy"] = len(right) / total
        # Recall per class shows a rare class that the model ignores.
        for value, count in Counter(want[field] for want in expected).items():
            metrics[f"{field}_recall_{value}"] = right.count(value) / count
    metrics["all_fields_accuracy"] = sum(all_right) / total
    return metrics


def majority_answer(train_rows: list[dict]) -> dict:
    """The most common value of each field. Any useful model has to beat this."""
    labels = expected_answers(train_rows)
    return {
        field: Counter(row[field] for row in labels).most_common(1)[0][0] for field in labels[0]
    }


def has_checkpoint() -> bool:
    return any(CHECKPOINT_DIR.glob("checkpoint-*"))


def train(model, tokenizer, train_rows: list[dict], validation_rows: list[dict]):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    def to_dataset(rows):
        return Dataset.from_list([{k: row[k] for k in ("prompt", "completion")} for row in rows])

    lora = LoraConfig(
        r=SETTINGS["lora_rank"],
        lora_alpha=SETTINGS["lora_alpha"],
        lora_dropout=SETTINGS["lora_dropout"],
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    has_gpu = torch.cuda.is_available()
    arguments = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=SETTINGS["epochs"],
        max_steps=2 if SMOKE_TEST else -1,
        learning_rate=SETTINGS["learning_rate"],
        per_device_train_batch_size=SETTINGS["batch_size"],
        per_device_eval_batch_size=SETTINGS["batch_size"],
        gradient_accumulation_steps=SETTINGS["gradient_accumulation"],
        warmup_steps=0.05,  # below 1 means a share of all steps
        lr_scheduler_type="cosine",
        # Batches of similar length waste less time on padding.
        train_sampling_strategy="group_by_length",
        # Cutting a long example would cut off the answer at its end. The
        # pipeline already limits the text to 4,000 characters.
        max_length=None,
        fp16=has_gpu,
        bf16=False,
        logging_steps=1 if SMOKE_TEST else 10,
        # Check the validation loss after every quarter of the training. Keep
        # the best checkpoint, and the last one to continue from.
        eval_strategy="steps",
        eval_steps=1 if SMOKE_TEST else 0.25,
        save_strategy="steps",
        save_steps=1 if SMOKE_TEST else 0.25,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=SETTINGS["seed"],
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=arguments,
        train_dataset=to_dataset(train_rows),
        eval_dataset=to_dataset(validation_rows),
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.train(resume_from_checkpoint=has_checkpoint())
    return trainer


def write_json(name: str, content) -> None:
    (OUTPUT_DIR / name).write_text(json.dumps(content, indent=2))


def main() -> None:
    # Kaggle gives two T4s. One is enough, and a 4 bit model should stay on one.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if ON_KAGGLE:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    import torch
    from transformers import AutoTokenizer

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, validation_rows = read_jsonl("train.jsonl"), read_jsonl("validation.jsonl")
    expected = expected_answers(validation_rows)
    tokenizer = AutoTokenizer.from_pretrained(SETTINGS["base_model"])
    model = load_model()

    # Score before training too. Without it there is no proof that training helped.
    before = predict(model, tokenizer, validation_rows)
    resumed = has_checkpoint()
    started = time.time()
    trainer = train(model, tokenizer, train_rows, validation_rows)
    train_seconds = time.time() - started
    after = predict(trainer.model, tokenizer, validation_rows)

    trainer.save_model(str(OUTPUT_DIR / "adapter"))
    write_json("history.json", trainer.state.log_history)
    write_json("dataset.json", json.loads(next(INPUT_DIR.rglob("dataset.json")).read_text()))
    write_json(
        "params.json",
        SETTINGS
        | {
            "smoke_test": SMOKE_TEST,
            "resumed": resumed,  # if true, train_seconds covers only the last session
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
            "packages": " ".join(PACKAGES),
        },
    )
    always = [majority_answer(train_rows)] * len(expected)
    metrics = {
        "majority": score(expected, always),
        "before": score(expected, [parse_answer(text) for text in before]),
        "after": score(expected, [parse_answer(text) for text in after]),
        "train_seconds": train_seconds,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
    }
    write_json("metrics.json", metrics)
    predictions = [
        {"issue_id": row["issue_id"], "expected": want, "before": old, "after": new}
        for row, want, old, new in zip(validation_rows, expected, before, after, strict=True)
    ]
    write_json("predictions.json", predictions)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
