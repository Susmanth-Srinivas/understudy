"""The prompt of the small model. Training and serving must use the same one."""

import json

from labeling.schema import FIELDS, build_user_prompt

# Much shorter than the big model's prompt. The small model learns the
# definitions from the examples, so it does not have to read them every time.
SYSTEM_PROMPT = "\n".join(
    ["Triage the GitHub issue. Answer with JSON only, using one value for each field."]
    + [f"{field}: {', '.join(choices)}" for field, choices in FIELDS.items()]
)


def build_messages(repo: str, title: str, body: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(repo, title, body)},
    ]


def build_answer(label: dict) -> str:
    """The exact text the model should write, always with the same field order."""
    return json.dumps({field: label[field] for field in FIELDS})
