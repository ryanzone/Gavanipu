import pytest
from pydantic import ValidationError

from graph.state import AgentState
from schemas.care_plan import Task
from schemas.patient import PatientProfile


def test_state_defaults():
    state = AgentState(profile=PatientProfile(), documents=[])
    assert state.instructions == state.rejected == state.conflicts == []
    assert state.rejected_tasks == state.flags == state.errors == state.trace == []
    assert state.extracted is False
    assert state.plan is state.verification is state.safety is None
    assert state.extract_attempts == state.plan_attempts == state.turns == 0
    assert state.next_move == ""


def test_task_priority_rejects_unknown():
    with pytest.raises(ValidationError):
        Task(title="t", description="d", due=None, priority="urgent", instruction_ids=["i1"])
