import pytest
import requests
from pydantic import BaseModel

from llm.client import LLMClient, LLMError
from llm.config import Settings


class Answer(BaseModel):
    value: str


SETTINGS = Settings("http://x/v1", "m", "m", "m", 0.0, 100, 1000)


class Reply:
    def __init__(self, content, finish="stop"):
        self.body = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def fake_post(monkeypatch, *replies):
    calls = []
    queue = list(replies)

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(requests, "post", post)
    return calls


def ask(user="u"):
    return LLMClient(SETTINGS).structured("m", "s", user, Answer)


def test_sends_schema_and_disables_thinking(monkeypatch):
    calls = fake_post(monkeypatch, Reply('{"value": "ok"}'))
    assert ask() == Answer(value="ok")
    url, payload = calls[0]
    assert url.endswith("/chat/completions")
    assert payload["reasoning_effort"] == "none"
    assert payload["response_format"]["type"] == "json_schema"


def test_retries_invalid_json_once(monkeypatch):
    calls = fake_post(monkeypatch, Reply("nope"), Reply('{"value": "ok"}'))
    assert ask().value == "ok"
    assert len(calls) == 2
    calls = fake_post(monkeypatch, Reply("nope"), Reply("nope"))
    with pytest.raises(LLMError):
        ask()
    assert len(calls) == 2


def test_cut_off_reply_fails(monkeypatch):
    fake_post(monkeypatch, Reply('{"value": "ok"}', finish="length"))
    with pytest.raises(LLMError):
        ask()


def test_unreachable_server(monkeypatch):
    fake_post(monkeypatch, requests.ConnectionError("refused"))
    with pytest.raises(LLMError, match="http://x/v1"):
        ask()


def test_oversized_prompt_refused(monkeypatch):
    calls = fake_post(monkeypatch)
    with pytest.raises(LLMError):
        ask("x" * 8000)
    assert calls == []


def test_non_english_text_is_counted_conservatively(monkeypatch):
    calls = fake_post(monkeypatch)
    with pytest.raises(LLMError, match="too long"):
        ask("\u0926" * 1200)
    assert calls == []


@pytest.mark.parametrize("body", [
    {"choices": None}, {"choices": [{}]}, {"choices": [{"message": None}]},
])
def test_malformed_server_reply(monkeypatch, body):
    reply = Reply("")
    reply.body = body
    fake_post(monkeypatch, reply, reply)
    with pytest.raises(LLMError):
        ask()
