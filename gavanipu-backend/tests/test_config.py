import pytest

import llm.config
from llm.config import load_settings

NAMES = ["LLM_PROVIDER", "GROQ_CLOUD", "GROQ_MODEL", "LM_STUDIO_BASE_URL", "DOCUMENT_MODEL",
         "CARE_MODEL", "COORDINATOR_MODEL", "DOCUMENT_CONTEXT", "TEMPERATURE", "MAX_TOKENS"]


def settings(monkeypatch, tmp_path, **env):
    monkeypatch.setattr(llm.config, "ENV_FILE", tmp_path / "none")
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return load_settings()


def test_lm_studio_is_the_default_and_gets_no_key(monkeypatch, tmp_path):
    s = settings(monkeypatch, tmp_path, GROQ_CLOUD="secret")
    assert s.base_url == "http://localhost:1234/v1" and s.api_key == ""


def test_groq_provider(monkeypatch, tmp_path):
    s = settings(monkeypatch, tmp_path, LLM_PROVIDER="groq", GROQ_CLOUD=" secret ",
                 DOCUMENT_MODEL="local-only", MAX_TOKENS="4096")
    assert s.base_url == "https://api.groq.com/openai/v1"
    assert s.document_model == s.care_model == s.coordinator_model == "qwen/qwen3.8-27b"
    assert (s.api_key, s.max_tokens, s.context_tokens) == ("secret", 2000, 8000)
    assert "secret" not in repr(s)


def test_groq_without_a_key(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="GROQ_CLOUD"):
        settings(monkeypatch, tmp_path, LLM_PROVIDER="groq")
