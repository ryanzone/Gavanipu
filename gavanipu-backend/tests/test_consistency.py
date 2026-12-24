from graph.state import AgentState
from schemas.care_plan import Instruction, Plan, Task
from schemas.patient import Document, PatientProfile
from workflow.consistency import analyze_consistency


def test_detects_stop_vs_continue_and_dose_conflicts():
    state = AgentState(
        profile=PatientProfile(),
        documents=[
            Document(id="d1", text="Stop Metformin 500 mg daily."),
            Document(id="d2", text="Continue Metformin 1000 mg daily."),
        ],
        instructions=[
            Instruction(id="i1", type="medication", text="Stop Metformin 500 mg", when="daily", source_doc="d1", quote="Stop Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Continue Metformin 1000 mg", when="daily", source_doc="d2", quote="Continue Metformin 1000 mg daily.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    kinds = {c["kind"] for c in res.contradictions}
    assert "medication_action_conflict" in kinds
    assert "medication_dose_conflict" in kinds


def test_detects_unsupported_absolute_date_from_relative_source():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Get a blood test before that visit.")],
        instructions=[
            Instruction(id="i1", type="test", text="Get a blood test", when="before that visit", source_doc="d1", quote="Get a blood test before that visit.", ambiguity=None)
        ],
        plan=Plan(
            tasks=[Task(title="Blood test", description="Do test on 5 January 2027.", due="5 January 2027", priority="high", instruction_ids=["i1"])],
            timeline=[],
        ),
    )
    res = analyze_consistency(state)
    assert len(res.unsupported_dates) == 1
    assert "5 january 2027" in res.unsupported_dates[0]["invented_dates"]


def test_detects_unextracted_allergies_and_results_plus_language_limit():
    state = AgentState(
        profile=PatientProfile(language="hi", accessibility_needs=["simple words"]),
        documents=[Document(id="d1", text="Allergies: Penicillin\nResult: HbA1c 8.1%\nTake Metformin 500 mg twice daily.")],
        instructions=[
            Instruction(id="i1", type="medication", text="Take Metformin 500 mg", when="twice daily", source_doc="d1", quote="Take Metformin 500 mg twice daily.", ambiguity=None)
        ],
        plan=Plan(
            tasks=[Task(title="Metformin", description="Titrate prophylaxis to reduce hypoglycemia risk.", due="twice daily", priority="medium", instruction_ids=["i1"])],
            timeline=[],
        ),
    )
    res = analyze_consistency(state)
    codes = {m["code"] for m in res.missing_info}
    assert "ESC-002" in codes
    assert "ESC-003" in codes
    assert res.language_limitation is not None
    assert len(res.accessibility_issues) == 1


def test_different_clinics_on_different_dates_are_not_a_conflict():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Visit diabetes clinic on 12 January 2027. Visit cardiology clinic on 20 January 2027.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="Visit diabetes clinic", when="12 January 2027", source_doc="d1", quote="Visit diabetes clinic on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="follow_up", text="Visit cardiology clinic", when="20 January 2027", source_doc="d1", quote="Visit cardiology clinic on 20 January 2027.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert res.contradictions == []


def test_cross_sentence_date_in_same_doc_still_flagged_as_unsupported():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Return to diabetes clinic on 12 January 2027. Get a fasting blood sugar test before that visit.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="Return to diabetes clinic", when="12 January 2027", source_doc="d1", quote="Return to diabetes clinic on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="test", text="Get a fasting blood sugar test", when="before that visit", source_doc="d1", quote="Get a fasting blood sugar test before that visit.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Clinic", description="Return to clinic.", due="12 January 2027", priority="high", instruction_ids=["i1"]),
                Task(title="Lab", description="Get test on 12 January 2027.", due="12 January 2027", priority="high", instruction_ids=["i2"]),
            ],
            timeline=[],
        ),
    )
    res = analyze_consistency(state)
    assert len(res.unsupported_dates) == 1
    assert res.unsupported_dates[0]["task_title"] == "Lab"
