from pathlib import Path

from graph.state import AgentState
from schemas.care_plan import Instruction, Plan, Task
from schemas.patient import Document, PatientProfile
from workflow.appointments import extract_appointments
from workflow.contracts import DatePrecision, WorkflowCarePlanResult
from workflow.pipeline import run_safety


def test_extracts_sample_appointments_prereq_and_non_advisory_questions():
    note = (Path(__file__).resolve().parents[1] / "samples" / "discharge_note.txt").read_text(encoding="utf-8")
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text=note)],
        instructions=[
            Instruction(id="i1", type="medication", text="Metformin 500 mg twice daily", when="twice daily", source_doc="d1", quote="Metformin 500 mg twice daily, with food.", ambiguity=None),
            Instruction(id="i2", type="follow_up", text="Return to the diabetes clinic", when="12 January 2027", source_doc="d1", quote="Return to the diabetes clinic on 12 January 2027.", ambiguity=None),
            Instruction(id="i3", type="test", text="Get a fasting blood sugar test", when="before that visit", source_doc="d1", quote="Get a fasting blood sugar test before that visit.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Metformin", description="Take Metformin 500 mg twice daily.", due="twice daily", priority="high", instruction_ids=["i1"]),
                Task(title="Diabetes clinic", description="Return to the diabetes clinic.", due="12 January 2027", priority="high", instruction_ids=["i2"]),
                Task(title="Blood sugar test", description="Get a fasting blood sugar test before that visit.", due="before that visit", priority="high", instruction_ids=["i3"]),
            ],
            timeline=[],
        ),
        verification="passed",
    )
    appointments = extract_appointments(state)
    assert len(appointments) == 2

    appt = appointments[0]
    assert appt.kind == "appointment"
    assert appt.when == "12 January 2027"
    assert appt.date_precision == DatePrecision.exact
    assert set(appt.instruction_ids) == {"i2", "i3"}
    assert any("fasting blood sugar test" in item.lower() for item in appt.to_bring_or_do)
    assert appt.questions_for_clinician
    assert all(q.endswith("?") for q in appt.questions_for_clinician)

    lab = appointments[1]
    assert lab.kind == "test"
    assert lab.when == "before that visit"
    assert lab.date_precision == DatePrecision.relative
    assert lab.instruction_ids == ["i3"]
    assert any("fast" in q.lower() for q in lab.questions_for_clinician)

    report, updated_plan = run_safety(state)
    result = WorkflowCarePlanResult(
        status="verified",
        instructions=state.instructions,
        tasks=updated_plan.tasks,
        timeline=updated_plan.timeline,
        flags=[],
        trace=[],
        safety_report=report,
    )
    assert len(result.appointments) == 2
    assert [t.task_title for t in result.timeline] == ["Blood sugar test", "Diabetes clinic"]
    assert [t.when for t in result.timeline] == ["before that visit", "12 January 2027"]
    assert [r.task_title for r in result.recurring_items] == ["Metformin"]


def test_only_explicit_bring_items_are_listed():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Return to clinic on 12 January 2027. Bring your medication list.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="Return to clinic", when="12 January 2027", source_doc="d1", quote="Return to clinic on 12 January 2027. Bring your medication list.", ambiguity=None),
        ],
    )
    appointments = extract_appointments(state)
    assert appointments[0].to_bring_or_do == ["Bring your medication list"]


def test_prerequisite_is_not_linked_to_unrelated_visits():
    def instruction(id, kind, doc, text, when=None):
        return Instruction(id=id, type=kind, source_doc=doc, text=text, quote=text,
                           when=when, ambiguity=None)

    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="a", text="Clinic visit. Test before that visit."),
                   Document(id="b", text="Another clinic visit.")],
        instructions=[
            instruction("i1", "follow_up", "a", "Clinic visit"),
            instruction("i2", "follow_up", "b", "Another clinic visit"),
            instruction("i3", "test", "a", "Test before that visit", "before that visit"),
        ],
    )
    items = extract_appointments(state)
    assert items[0].instruction_ids == ["i1", "i3"]
    assert items[1].instruction_ids == ["i2"]


def test_ambiguous_prerequisite_does_not_guess_a_visit():
    state = AgentState(
        profile=PatientProfile(), documents=[Document(id="d", text="Visits. Test before that visit.")],
        instructions=[
            Instruction(id="a", type="follow_up", text="First visit", source_doc="d", quote="Visits.", when=None, ambiguity=None),
            Instruction(id="b", type="follow_up", text="Second visit", source_doc="d", quote="Visits.", when=None, ambiguity=None),
            Instruction(id="c", type="test", text="Test", source_doc="d", quote="Test before that visit.", when="before that visit", ambiguity=None),
        ],
    )
    assert [a.instruction_ids for a in extract_appointments(state)] == [["a"], ["b"], ["c"]]


def test_detected_conflict_adds_clinician_question():
    state = AgentState(
        profile=PatientProfile(),
        documents=[
            Document(id="d1", text="Stop aspirin. Follow up at clinic on 12 January 2027."),
            Document(id="d2", text="Take aspirin 75 mg daily."),
        ],
        instructions=[
            Instruction(id="i1", type="medication", text="Stop aspirin", when=None, source_doc="d1", quote="Stop aspirin.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take aspirin 75 mg", when="daily", source_doc="d2", quote="Take aspirin 75 mg daily.", ambiguity=None),
            Instruction(id="i3", type="follow_up", text="Follow up at clinic", when="12 January 2027", source_doc="d1", quote="Follow up at clinic on 12 January 2027.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Aspirin", description="Review aspirin.", due="daily", priority="high", instruction_ids=["i1", "i2"]),
                Task(title="Clinic", description="Follow up at clinic.", due="12 January 2027", priority="high", instruction_ids=["i3"]),
            ],
            timeline=[],
        ),
        conflicts=[],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any("conflicting instructions" in q.lower() for q in report.appointments[0].questions_for_clinician)


def test_daily_fasting_blood_sugar_is_not_treated_as_visit_prerequisite():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Return to the clinic on 12 January 2027. Check your fasting blood sugar every morning.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="Return to the clinic", when="12 January 2027", source_doc="d1", quote="Return to the clinic on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="test", text="Check your fasting blood sugar", when="every morning", source_doc="d1", quote="Check your fasting blood sugar every morning.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Clinic", description="Return to the clinic.", due="12 January 2027", priority="high", instruction_ids=["i1"]),
                Task(title="Morning blood sugar", description="Check your fasting blood sugar every morning.", due="every morning", priority="medium", instruction_ids=["i2"]),
            ],
            timeline=[],
        ),
        verification="passed",
    )
    report, updated_plan = run_safety(state)
    clinic_appt = next(a for a in report.appointments if a.kind == "appointment")
    assert clinic_appt.instruction_ids == ["i1"]
    assert clinic_appt.to_bring_or_do == []
    assert [t.task_title for t in updated_plan.timeline] == ["Clinic"]
    assert [r.task_title for r in report.recurring_items] == ["Morning blood sugar"]


def test_no_allergy_question_when_allergies_none_or_nkda():
    for text in (
        "Allergies: none\nReturn to clinic on 12 January 2027.",
        "Allergies: None known.\nReturn to clinic on 12 January 2027.",
        "Allergies: NKDA\nReturn to clinic on 12 January 2027.",
    ):
        state = AgentState(
            profile=PatientProfile(),
            documents=[Document(id="d1", text=text)],
            instructions=[
                Instruction(id="i1", type="follow_up", text="Return to clinic", when="12 January 2027", source_doc="d1", quote="Return to clinic on 12 January 2027.", ambiguity=None),
            ],
        )
        appointments = extract_appointments(state)
        assert not any("allerg" in q.lower() for q in appointments[0].questions_for_clinician), text


def test_no_result_question_when_results_none_and_named_visit_links_correctly():
    st_none = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Results: none\nReturn to clinic on 12 January 2027.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="Return to clinic", when="12 January 2027", source_doc="d1", quote="Return to clinic on 12 January 2027.", ambiguity=None),
        ],
    )
    assert extract_appointments(st_none)[0].questions_for_clinician == []

    # When two visits exist in the same doc, "before the cardiology visit" links uniquely to cardiology.
    st_named = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Diabetes clinic on 12 January 2027. Cardiology clinic on 20 January 2027. Get an ECG before the cardiology visit.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="Diabetes clinic", when="12 January 2027", source_doc="d1", quote="Diabetes clinic on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="follow_up", text="Cardiology clinic", when="20 January 2027", source_doc="d1", quote="Cardiology clinic on 20 January 2027.", ambiguity=None),
            Instruction(id="i3", type="test", text="Get an ECG", when="before the cardiology visit", source_doc="d1", quote="Get an ECG before the cardiology visit.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Diabetes", description="Diabetes clinic.", due="12 January 2027", priority="high", instruction_ids=["i1"]),
                Task(title="Cardiology", description="Cardiology clinic.", due="20 January 2027", priority="high", instruction_ids=["i2"]),
                Task(title="ECG", description="Get an ECG before the cardiology visit.", due="before the cardiology visit", priority="high", instruction_ids=["i3"]),
            ],
            timeline=[],
        ),
        verification="passed",
    )
    report, updated_plan = run_safety(st_named)
    appts = {a.title: a for a in report.appointments if a.kind == "appointment"}
    assert appts["Diabetes clinic"].instruction_ids == ["i1"]
    assert appts["Cardiology clinic"].instruction_ids == ["i2", "i3"]
    assert [(t.task_title, t.when) for t in updated_plan.timeline] == [
        ("Diabetes", "12 January 2027"),
        ("ECG", "before the cardiology visit"),
        ("Cardiology", "20 January 2027"),
    ]


def test_single_line_headers_and_negated_bring_are_handled_cleanly():
    st_single = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Allergies: none. Result: HbA1c 8.1%. Return to clinic on 12 January 2027. Do not bring old pills. Bring your ID.")],
        instructions=[
            Instruction(
                id="i1",
                type="follow_up",
                text="Return to clinic",
                when="12 January 2027",
                source_doc="d1",
                quote="Return to clinic on 12 January 2027. Do not bring old pills. Bring your ID.",
                ambiguity=None,
            ),
        ],
    )
    appt = extract_appointments(st_single)[0]
    assert appt.to_bring_or_do == ["Bring your ID"]
    assert not any("allerg" in q.lower() for q in appt.questions_for_clinician)
    assert appt.questions_for_clinician == [
        "Could you explain what my recorded result (HbA1c 8.1%) means for my follow-up plan?"
    ]
