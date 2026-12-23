from agents.care_planning import run_planning
from graph.state import AgentState
from llm.client import LLMError
from schemas.care_plan import Instruction, Plan, Task, TimelineItem
from schemas.patient import PatientProfile
from tests.fakes import FakeClient


def instruction(id, text, when=None):
    return Instruction(id=id, type="follow_up", text=text, when=when, source_doc="d1", quote=text, ambiguity=None)


def task(title, ids, due=None):
    return Task(title=title, description="d", due=due, priority="low", instruction_ids=ids)


def state(**extra):
    return AgentState(
        profile=PatientProfile(), documents=[],
        instructions=[instruction("i1", "See doctor", "5 January"), instruction("i2", "Rest")],
        **extra,
    )


def plan(tasks, timeline=()):
    return Plan(tasks=tasks, timeline=list(timeline))


def test_rejects_uncited_tasks():
    reply = plan(
        [task("good", ["i1"]), task("none", []), task("unknown", ["i1", "i9"])],
        [TimelineItem(when="5 January", task_title="good"), TimelineItem(when="5 January", task_title="none")],
    )
    update = run_planning(state(), FakeClient([reply]), "m")
    assert [t.title for t in update["plan"].tasks] == ["good"]
    assert update["rejected_tasks"] == ["none", "unknown"]
    assert [i.task_title for i in update["plan"].timeline] == ["good"]
    assert len(update["flags"]) == 3  # two rejections and i2 left without a task


def test_missing_date_stays_empty():
    update = run_planning(state(), FakeClient([plan([task("rest", ["i2"])])]), "m")
    assert update["plan"].tasks[0].due is None


def test_invented_dates_are_removed():
    reply = plan(
        [task("rest", ["i2"], due="9 March"), task("see", ["i1"], due="5 January")],
        [TimelineItem(when="9 March", task_title="rest"), TimelineItem(when="5 January", task_title="see")],
    )
    update = run_planning(state(), FakeClient([reply]), "m")
    assert [t.due for t in update["plan"].tasks] == [None, "5 January"]
    assert [i.task_title for i in update["plan"].timeline] == ["see"]


def test_retry_replaces_rejections():
    before = state(rejected_tasks=["x"], flags=["Task rejected, cites no known instruction: x", "keep"], plan_attempts=1)
    update = run_planning(before, FakeClient([plan([task("good", ["i1", "i2"])])]), "m")
    assert update["rejected_tasks"] == []
    assert update["flags"] == ["keep"]
    assert update["plan_attempts"] == 2


def test_rejected_instructions_not_sent():
    client = FakeClient([plan([])])
    run_planning(state(rejected=[instruction("i3", "SECRET-REJECTED")]), client, "m")
    assert "SECRET-REJECTED" not in client.calls[0]["user"]
    assert "See doctor" in client.calls[0]["user"]


def test_failure():
    update = run_planning(state(), FakeClient([LLMError("boom")]), "m")
    assert update.get("plan") is None
    assert update["plan_attempts"] == 1
    assert "boom" in update["errors"][-1]


def medication_state():
    item = Instruction(id="i1", type="medication", text="Metformin", when="twice daily",
                       source_doc="d1", quote="Metformin", ambiguity=None)
    return AgentState(profile=PatientProfile(), documents=[], instructions=[item])


def test_instruction_without_a_task_is_flagged_and_cleared_on_retry():
    update = run_planning(state(), FakeClient([plan([task("see", ["i1"])])]), "m")
    assert update["flags"] == ["No task covers i2: Rest"]
    retry = run_planning(state(flags=update["flags"]), FakeClient([plan([task("a", ["i1", "i2"])])]), "m")
    assert retry["flags"] == []


def test_reworded_date_becomes_the_stated_one():
    update = run_planning(state(), FakeClient([plan([task("see", ["i1"], due="on 5 January")])]), "m")
    assert update["plan"].tasks[0].due == "5 January"


def test_unmatched_date_is_flagged():
    update = run_planning(state(), FakeClient([plan([task("rest", ["i2"], due="9 March")])]), "m")
    assert any("9 March" in f for f in update["flags"])


def test_timeline_cannot_show_another_tasks_date():
    both = AgentState(profile=PatientProfile(), documents=[], instructions=[
        instruction("i1", "Visit", "12 January"), instruction("i2", "Blood test", "5 January")])
    reply = plan(
        [task("Visit", ["i1"], "12 January"), task("Test", ["i2"], "5 January")],
        [TimelineItem(when="12 January", task_title="Test"), TimelineItem(when="5 January", task_title="Visit")],
    )
    timeline = run_planning(both, FakeClient([reply]), "m")["plan"].timeline
    assert [(i.task_title, i.when) for i in timeline] == [("Test", "5 January"), ("Visit", "12 January")]


def test_medication_description_states_the_frequency():
    update = run_planning(medication_state(), FakeClient([plan([task("Metformin", ["i1"])])]), "m")
    assert "twice daily" in update["plan"].tasks[0].description
