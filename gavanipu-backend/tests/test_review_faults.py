"""False safety alarm, unchecked frequency, and unseen stop-versus-take clash."""
import pytest

from graph.state import AgentState
from rag.verify import verify_node
from schemas.care_plan import Instruction, Plan, Task
from schemas.patient import PatientProfile
from workflow.consistency import analyze_consistency
from workflow.pipeline import run_safety


def item(id, quote, type="medication", when=None):
    return Instruction(id=id, type=type, text=quote, when=when, source_doc="d1", quote=quote, ambiguity=None)


def state(instructions, descriptions=()):
    tasks = [Task(title="Task", description=d, due=None, priority="high", instruction_ids=[i.id])
             for i, d in zip(instructions, descriptions)]
    return AgentState(profile=PatientProfile(), documents=[], instructions=instructions,
                      plan=Plan(tasks=tasks, timeline=[]))


def diagnosis_blocked(description):
    warning = item("i1", "Go to the emergency department if you have chest pain.", "warning_sign")
    report, _ = run_safety(state([warning], [description]))
    return any(f.rule_id == "SAF-001" for f in report.findings)


@pytest.mark.parametrize("description", [
    "If you have chest pain, confusion, or trouble breathing, go to the emergency room.",
    "Call for help whenever you have trouble breathing.",
    "You have a follow-up appointment at the clinic.",
])
def test_conditions_and_appointments_are_not_a_diagnosis(description):
    assert not diagnosis_blocked(description)


@pytest.mark.parametrize("description", [
    "You have diabetes.",
    "If your sugar is high, you have diabetes.",
])
def test_real_diagnosis_is_still_blocked(description):
    assert diagnosis_blocked(description)


def frequency_result(source, description):
    return verify_node(state([item("i1", source)], [description]))["verification"]


@pytest.mark.parametrize("source, description", [
    ("Take Metformin 500 mg twice daily.", "Take Metformin three times a day."),
    ("Take Metformin 500 mg twice daily.", "Take Metformin once a day."),
    ("Take Metformin 500 mg twice daily.", "Take Metformin daily."),
    ("Take Aspirin 75 mg daily.", "Take Aspirin every 6 hours."),
    ("Take Alendronate 70 mg once a week.", "Take Alendronate daily."),
])
def test_wrong_frequency_fails_verification(source, description):
    assert frequency_result(source, description) == "failed"


@pytest.mark.parametrize("source, description", [
    ("Take Metformin 500 mg twice daily.", "Take it two times a day. (twice daily)"),
    ("Take Metformin 500 mg twice daily.", "Your daily medicine: take it twice every day."),
    ("Take Aspirin 75 mg once a day.", "Take Aspirin every day."),
    ("Take Metformin 500 mg 2 times per day.", "Take Metformin twice-daily."),
])
def test_same_frequency_in_other_words_passes(source, description):
    assert frequency_result(source, description) != "failed"


def clashes(*quotes):
    items = [item(f"i{n}", q) for n, q in enumerate(quotes, 1)]
    return analyze_consistency(state(items)).contradictions


@pytest.mark.parametrize("take", ["Take aspirin 75 mg daily.", "Take 75 mg of aspirin daily."])
def test_stop_against_take_is_a_clash(take):
    assert clashes("Stop aspirin.", take)


def test_avoiding_something_else_is_not_a_clash():
    assert not clashes("Take Metformin 500 mg, avoid alcohol.", "Take Metformin with food.")


def test_two_take_instructions_are_not_a_clash():
    assert not clashes("Take aspirin 75 mg daily.", "Take aspirin with food.")
