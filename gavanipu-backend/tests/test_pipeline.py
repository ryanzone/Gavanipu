import pytest

import graph.build
from llm.client import LLMError
from llm.config import Settings
from pipeline import run_pipeline
from schemas.patient import Document, PatientProfile
from tests.fakes import FakeClient

SETTINGS = Settings("http://x/v1", "m", "m", "m", 0.0, 100, 1000)
DOCS = [Document(id="d1", text="See the doctor on 5 January.")]
GO = {"choice": "plan", "reason": "ready"}


def extraction(ambiguity=None):
    return {"conflicts": [], "instructions": [{
        "type": "follow_up", "text": "See the doctor", "when": "5 January",
        "source_doc": "d1", "quote": "See the doctor", "ambiguity": ambiguity,
    }]}


PLAN = {"timeline": [], "tasks": [{
    "title": "Visit", "description": "d", "due": "5 January",
    "priority": "high", "instruction_ids": ["i1"],
}]}


def run(replies, documents=DOCS):
    client = FakeClient(replies)
    return run_pipeline(documents, PatientProfile(), client=client, settings=SETTINGS), client


def test_happy_path():
    result, _ = run([extraction(), GO, PLAN])
    assert result.status == "unverified"
    assert [t.title for t in result.tasks] == ["Visit"]
    moves = [line.split()[1].rstrip(":") for line in result.trace]
    assert moves == ["extract", "plan", "verify", "safety", "finish"]


def test_any_flag_needs_review():
    result, _ = run([extraction("which doctor"), GO, PLAN])
    assert result.status == "needs_review"


def test_blank_document():
    result, client = run([], [Document(id="d1", text="  ")])
    assert result.status == "needs_review"
    assert client.calls == []


def test_server_down():
    result, _ = run([LLMError("server down"), LLMError("server down")])
    assert result.status == "needs_review"
    assert any("server down" in flag for flag in result.flags)


def test_duplicate_document_ids():
    with pytest.raises(ValueError):
        run([], DOCS + DOCS)


@pytest.mark.parametrize("outcome, status", [("passed", "verified"), ("failed", "needs_review")])
def test_status_follows_teammate_results(monkeypatch, outcome, status):
    monkeypatch.setattr(graph.build, "verify", lambda state: {"verification": outcome})
    monkeypatch.setattr(graph.build, "safety", lambda state: {"safety": "passed"})
    result, _ = run([extraction(), GO, PLAN])
    assert result.status == status
