
import os
import sys
import time
import warnings
from pathlib import Path

import requests

# Make project root available for importing mock_llm.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3

MODEL = "openai/gpt-4o-mini"
LIVE_URL = os.getenv(
    "LLM_API_URL",
    "https://openrouter.ai/api/v1/chat/completions"
)


def normalize_messages(messages):
    """Convert LangChain messages or dictionaries into API-compatible messages."""

    normalized = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in messages:
        if isinstance(message, dict):
            normalized.append({
                "role": message["role"],
                "content": message["content"]
            })
        else:
            normalized.append({
                "role": role_mapping.get(message.type, message.type),
                "content": message.content
            })

    return normalized


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Call the offline mock API or configured live API.

    Retries HTTP 429 responses up to three times with exponential backoff.
    Returns generated text only when the API responds successfully.
    """

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        url = LIVE_URL
        post_function = requests.post

    else:
        api_key = "mock-token"
        url = mock_llm.URL
        post_function = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": normalize_messages(messages),
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):

        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:

            result = response.json()

            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                warnings.warn(
                    "LLM response was truncated because max_tokens was reached.",
                    RuntimeWarning
                )

            return content

        if response.status_code == 429:

            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)

                print(
                    f"Rate limit encountered. "
                    f"Retry {attempt + 1}/{MAX_RETRIES} "
                    f"after {delay:.2f} seconds."
                )

                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM request failed: HTTP 429. "
                "Maximum retry attempts exceeded."
            )

        error_message = response.text

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed: HTTP {response.status_code}. "
                f"Details: {error_message}"
            )

        raise RuntimeError(
            f"Unexpected LLM API error: HTTP {response.status_code}. "
            f"Details: {error_message}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
