"""One call to LM Studio that returns a validated Pydantic object."""
from typing import TypeVar

import requests
from pydantic import BaseModel, ValidationError

from llm.config import Settings

T = TypeVar("T", bound=BaseModel)
TIMEOUT_SECONDS = 180


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def structured(self, model: str, system: str, user: str, schema: type[T]) -> T:
        # Rough estimate of 4 characters per token. Non-English text uses more.
        needed = len(system + user) // 4 + self.settings.max_tokens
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
                    "schema": schema.model_json_schema(),
                },
            },
        }

        for attempt in (1, 2):
            choice = self._post(payload)
            if choice.get("finish_reason") == "length":
                raise LLMError("The model reply was cut off at the token limit.")
            try:
                return schema.model_validate_json(choice["message"].get("content") or "")
            except ValidationError as error:
                if attempt == 2:
                    raise LLMError(f"The model returned invalid JSON twice: {error}") from error

    def _post(self, payload: dict) -> dict:
        url = f"{self.settings.base_url}/chat/completions"
        try:
            response = requests.post(url, json=payload, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.json()["choices"][0]
        except (requests.RequestException, ValueError, KeyError, IndexError) as error:
            raise LLMError(f"LM Studio request to {url} failed: {error}") from error
