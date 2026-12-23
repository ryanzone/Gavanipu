import pytest

from agents.coordinator import coordinate, legal_moves
from graph.state import AgentState
from llm.client import LLMError
from schemas.care_plan import Instruction, Plan
from schemas.patient import PatientProfile
from tests.fakes import FakeClient

ITEM = Instruction(id="i1", type="other", text="t", when=None, source_doc="d1", quote="t", ambiguity=None)
PLAN = Plan(tasks=[], timeline=[])
PLANNED = dict(extracted=True, instructions=[ITEM], plan=PLAN, plan_attempts=1)


def state(**fields):
    return AgentState(profile=PatientProfile(), documents=[], **fields)


@pytest.mark.parametrize("fields, moves", [
    ({}, ["extract"]),
    (dict(extract_attempts=1), ["extract", "stop_for_review"]),
    (dict(extract_attempts=2), ["stop_for_review"]),
    (dict(extracted=True), ["stop_for_review"]),
    (dict(extracted=True, instructions=[ITEM]), ["plan", "stop_for_review"]),
    (dict(extracted=True, instructions=[ITEM], plan_attempts=1), ["plan", "stop_for_review"]),
    (dict(extracted=True, instructions=[ITEM], plan_attempts=2), ["stop_for_review"]),
    (dict(PLANNED, rejected_tasks=["x"]), ["plan", "verify"]),
    (dict(PLANNED, rejected_tasks=["x"], plan_attempts=2), ["verify"]),
    (PLANNED, ["verify"]),
    (dict(PLANNED, verification="not_run"), ["safety"]),
    (dict(PLANNED, verification="not_run", safety="not_run"), ["finish"]),
])
def test_legal_moves(fields, moves):
    assert legal_moves(state(**fields)) == moves


def test_single_move_needs_no_model():
    client = FakeClient([])
    update = coordinate(state(), client, "m")
    assert update["next_move"] == "extract" and update["turns"] == 1
    assert client.calls == []


def test_model_choice_is_followed_and_traced():
    client = FakeClient([{"choice": "plan", "reason": "ready"}])
    update = coordinate(state(extracted=True, instructions=[ITEM]), client, "m")
    assert update["next_move"] == "plan"
    assert update["trace"] == ["1. plan: ready"]


@pytest.mark.parametrize("reply", [{"choice": "finish", "reason": "r"}, LLMError("down")])
def test_bad_choice_stops_when_it_can(reply):
    update = coordinate(state(extracted=True, instructions=[ITEM]), FakeClient([reply]), "m")
    assert update["next_move"] == "stop_for_review"


def test_bad_choice_verifies_when_stop_is_not_legal():
    update = coordinate(state(**PLANNED, rejected_tasks=["x"]), FakeClient([LLMError("down")]), "m")
    assert update["next_move"] == "verify"


def test_turn_cap():
    update = coordinate(state(turns=10), FakeClient([]), "m")
    assert update["next_move"] == "stop_for_review"
    assert update["flags"]


def test_document_text_is_not_sent_to_the_coordinator():
    client = FakeClient([{"choice": "plan", "reason": "r"}])
    coordinate(state(extracted=True, instructions=[ITEM], flags=["SECRET"], errors=["SECRET"]), client, "m")
    assert "SECRET" not in client.calls[0]["user"]
