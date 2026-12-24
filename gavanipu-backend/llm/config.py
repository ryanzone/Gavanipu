"""Settings read from the .env file at the repo root."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_MODEL = "qwen/qwen3.5-9b"
GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "qwen/qwen3.8-27b"


@dataclass(frozen=True)
class Settings:
    base_url: str
    document_model: str
    care_model: str
    coordinator_model: str
    temperature: float
    max_tokens: int
    context_tokens: int
    api_key: str = field(default="", repr=False)


def load_settings() -> Settings:
    load_dotenv(ENV_FILE)
    if os.getenv("LLM_PROVIDER", "lmstudio").strip().lower() == "groq":
        return _groq_settings()
    care_model = os.getenv("CARE_MODEL", DEFAULT_MODEL)
    return Settings(
        base_url=os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1").rstrip("/"),
        document_model=os.getenv("DOCUMENT_MODEL", DEFAULT_MODEL),
        care_model=care_model,
        coordinator_model=os.getenv("COORDINATOR_MODEL", care_model),
        temperature=float(os.getenv("TEMPERATURE", "0")),
        max_tokens=int(os.getenv("MAX_TOKENS", "4096")),
        context_tokens=int(os.getenv("DOCUMENT_CONTEXT", "8192")),
    )


def _groq_settings() -> Settings:
    key = os.getenv("GROQ_CLOUD", "").strip()
    if not key:
        raise ValueError("LLM_PROVIDER is groq but GROQ_CLOUD is empty.")
    model = os.getenv("GROQ_MODEL", GROQ_MODEL)
    # The free tier allows 8000 tokens a minute, so one request must fit in that.
    return Settings(GROQ_URL, model, model, model, float(os.getenv("TEMPERATURE", "0")),
                    max_tokens=2000, context_tokens=8000, api_key=key)
