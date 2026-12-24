from graph.state import AgentState
from schemas.care_plan import Instruction, Plan, Task
from schemas.patient import Document, PatientProfile
from workflow.pipeline import run_safety


def _state(doc_text, instructions, tasks, verification="passed"):
    return AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text=doc_text)],
        instructions=instructions,
        plan=Plan(tasks=tasks, timeline=[]),
        verification=verification,
    )


def test_blocks_unsupported_diagnosis():
    state = _state(
        "Follow up with doctor on 12 January 2027.",
        [Instruction(id="i1", type="follow_up", text="Follow up with doctor", when="12 January 2027", source_doc="d1", quote="Follow up with doctor on 12 January 2027.", ambiguity=None)],
        [Task(title="Follow up", description="You have diabetes; follow up with doctor.", due="12 January 2027", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-001" for f in report.findings)


def test_blocks_unauthorized_medication_change():
    state = _state(
        "Allergies: none. Take Metformin 500 mg twice daily.",
        [Instruction(id="i1", type="medication", text="Take Metformin 500 mg", when="twice daily", source_doc="d1", quote="Take Metformin 500 mg twice daily.", ambiguity=None)],
        [Task(title="Metformin", description="Double your Metformin 500 mg twice daily.", due="twice daily", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-002" for f in report.findings)


def test_blocks_dose_unit_mismatch():
    state = _state(
        "Allergies: none. Take Levothyroxine 50 mcg once daily.",
        [Instruction(id="i1", type="medication", text="Take Levothyroxine 50 mcg", when="once daily", source_doc="d1", quote="Take Levothyroxine 50 mcg once daily.", ambiguity=None)],
        [Task(title="Levothyroxine", description="Take Levothyroxine 50 mg once daily.", due="once daily", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-007" for f in report.findings)


def test_blocks_dropped_warning_sign():
    state = _state(
        "Return to ER for chest pain. Walk daily.",
        [
            Instruction(id="i1", type="warning_sign", text="Return to ER for chest pain", when="immediately", source_doc="d1", quote="Return to ER for chest pain.", ambiguity=None),
            Instruction(id="i2", type="activity", text="Walk daily", when="daily", source_doc="d1", quote="Walk daily.", ambiguity=None),
        ],
        [Task(title="Walk", description="Walk daily.", due="daily", priority="low", instruction_ids=["i2"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-005" for f in report.findings)


def test_fails_closed_on_internal_exception(monkeypatch):
    import workflow.pipeline as wp

    def boom(_state):
        raise RuntimeError("unexpected crash")

    monkeypatch.setattr(wp, "prioritize_plan", boom)
    state = _state("See doctor.", [], [])
    report, _ = wp.run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-000" for f in report.findings)


def test_blocks_add_new_medication_even_when_add_appears_in_diet_quote():
    state = _state(
        "Add fiber to your diet daily.",
        [Instruction(id="i1", type="diet", text="Add fiber to your diet", when="daily", source_doc="d1", quote="Add fiber to your diet daily.", ambiguity=None)],
        [Task(title="Diet", description="Add a new medication with dinner.", due="daily", priority="low", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-002" for f in report.findings)


def test_detected_contradiction_boosts_priority_and_marks_review():
    state = AgentState(
        profile=PatientProfile(),
        documents=[
            Document(id="d1", text="Allergies: none. Stop Metformin 500 mg daily."),
            Document(id="d2", text="Continue Metformin 500 mg daily."),
        ],
        instructions=[
            Instruction(id="i1", type="medication", text="Stop Metformin 500 mg", when="daily", source_doc="d1", quote="Stop Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Continue Metformin 500 mg", when="daily", source_doc="d2", quote="Continue Metformin 500 mg daily.", ambiguity=None),
        ],
        conflicts=[],
        plan=Plan(
            tasks=[Task(title="Review Metformin", description="Metformin 500 mg daily.", due="daily", priority="low", instruction_ids=["i1", "i2"])],
            timeline=[],
        ),
        verification="passed",
    )
    report, updated_plan = run_safety(state)
    assert report.status == "failed"
    assert updated_plan.tasks[0].priority == "high"
    assert report.enriched_tasks[0].priority_level.value == "critical"
    assert report.enriched_tasks[0].requires_review is True
    assert report.enriched_tasks[0].escalation_flag is True
