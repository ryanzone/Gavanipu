"""Settings read from the .env file at the repo root."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_MODEL = "qwen/qwen3.5-9b"


@dataclass(frozen=True)
class Settings:
    base_url: str
    document_model: str
    care_model: str
    coordinator_model: str
    temperature: float
    max_tokens: int
    context_tokens: int


def load_settings() -> Settings:
    load_dotenv(ENV_FILE)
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
