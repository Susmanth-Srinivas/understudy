"""Create the Anthropic client, with a clear message if the key is missing."""

import os

import anthropic


def get_client() -> anthropic.Anthropic:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set. Put it in the .env file.")
    return anthropic.Anthropic()
