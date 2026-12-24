"""One model call (LM Studio or Groq) that returns a validated Pydantic object."""
import json
import time
from typing import TypeVar

import requests
from pydantic import BaseModel, ValidationError

from llm.config import Settings

T = TypeVar("T", bound=BaseModel)
TIMEOUT_SECONDS = 180
MAX_WAIT_SECONDS = 60
RATE_LIMIT_RETRIES = 3


class LLMError(Exception):
    pass


def _strict(node):
    """Strict JSON mode: every object lists all its fields and allows no others."""
    if isinstance(node, list):
        return [_strict(item) for item in node]
    if not isinstance(node, dict):
        return node
    node = {key: _strict(value) for key, value in node.items() if key != "default"}
    if "properties" in node:
        node["required"] = list(node["properties"])
        node["additionalProperties"] = False
    return node


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def structured(self, model: str, system: str, user: str, schema: type[T]) -> T:
        # Deliberately high estimate: 3 ASCII characters per token, 1 otherwise.
        text = system + user + json.dumps(schema.model_json_schema())
        ascii_count = sum(c.isascii() for c in text)
        needed = ascii_count // 3 + len(text) - ascii_count + self.settings.max_tokens
        if needed > self.settings.context_tokens:
            raise LLMError(
                f"Input too long: about {needed} tokens needed, "
                f"context is {self.settings.context_tokens}."
            )

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "reasoning_effort": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": _strict(schema.model_json_schema()),
                },
            },
        }

        for attempt in (1, 2):
            content, finish = self._post(payload)
            if finish == "length":
                raise LLMError("The model reply was cut off at the token limit.")
            try:
                return schema.model_validate_json(content)
            except ValidationError as error:
                if attempt == 2:
                    raise LLMError(f"The model returned invalid JSON twice: {error}") from error

    def _post(self, payload: dict) -> tuple[str, str | None]:
        url = f"{self.settings.base_url}/chat/completions"
        key = self.settings.api_key
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                response = requests.post(url, json=payload, headers=headers, timeout=TIMEOUT_SECONDS)
                if getattr(response, "status_code", 200) != 429:
                    break
                wait = float(response.headers.get("retry-after", MAX_WAIT_SECONDS))
                if attempt == RATE_LIMIT_RETRIES or wait > MAX_WAIT_SECONDS:
                    raise LLMError(f"Model rate limit reached. Try again in {wait:.0f} seconds.")
                time.sleep(wait)
            response.raise_for_status()
            choice = response.json()["choices"][0]
            return choice["message"].get("content") or "", choice.get("finish_reason")
        except (requests.RequestException, ValueError, KeyError, IndexError,
                TypeError, AttributeError) as error:
            raise LLMError(f"Model request to {url} failed: {error}") from error
