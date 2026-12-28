from graph.state import AgentState
from schemas.care_plan import Conflict, Instruction, Plan, Task
from schemas.patient import PatientProfile
from workflow.contracts import DatePrecision, PriorityLevel
from workflow.prioritizer import classify_date_precision, prioritize_plan


def _inst(id, type, text, when=None, ambiguity=None):
    return Instruction(
        id=id, type=type, text=text, when=when, source_doc="d1", quote=text, ambiguity=ambiguity
    )


def _task(title, ids, due=None, priority="low", description="d"):
    return Task(title=title, description=description, due=due, priority=priority, instruction_ids=ids)


def test_classify_date_precision():
    assert classify_date_precision("12 January 2027") == DatePrecision.exact
    assert classify_date_precision("before that visit") == DatePrecision.relative
    assert classify_date_precision("twice daily") == DatePrecision.window
    assert classify_date_precision("once weekly") == DatePrecision.window
    assert classify_date_precision("twice a week") == DatePrecision.window
    assert classify_date_precision("every morning") == DatePrecision.window
    assert classify_date_precision("monthly") == DatePrecision.window
    assert classify_date_precision(None) == DatePrecision.unspecified


def test_warning_sign_precedes_urgent_medication():
    state = AgentState(
        profile=PatientProfile(), documents=[],
        instructions=[
            _inst("i1", "medication", "Take Warfarin", "today"),
            _inst("i2", "warning_sign", "Go to ER for chest pain", "immediately"),
        ],
        plan=Plan(tasks=[
            _task("Medication", ["i1"], due="today"),
            _task("Emergency", ["i2"], due="immediately"),
        ], timeline=[]),
    )
    plan, _ = prioritize_plan(state)
    assert [t.title for t in plan.tasks] == ["Emergency", "Medication"]


def test_red_flag_beats_med_beats_lifestyle_and_rebuilds_timeline():
    state = AgentState(
        profile=PatientProfile(),
        documents=[],
        instructions=[
            _inst("i1", "activity", "Walk for 30 minutes", "on most days"),
            _inst("i2", "medication", "Metformin 500 mg", "twice daily"),
            _inst("i3", "warning_sign", "Go to ER for chest pain", "immediately"),
        ],
        plan=Plan(
            tasks=[
                _task("Walk", ["i1"], due="on most days", priority="high"),
                _task("Metformin", ["i2"], due="twice daily", priority="low"),
                _task("ER Warning", ["i3"], due="immediately", priority="low"),
            ],
            timeline=[],
        ),
    )
    updated, enriched = prioritize_plan(state)
    assert [t.title for t in updated.tasks] == ["ER Warning", "Metformin", "Walk"]
    assert [t.priority for t in updated.tasks] == ["high", "high", "low"]
    assert [e.priority_level for e in enriched] == [
        PriorityLevel.critical,
        PriorityLevel.high,
        PriorityLevel.low,
    ]
    assert updated.timeline == []


def test_prerequisite_test_comes_before_appointment_and_recurring_is_separate():
    from workflow.prioritizer import build_timeline_and_recurring

    state = AgentState(
        profile=PatientProfile(),
        documents=[],
        instructions=[
            _inst("i1", "follow_up", "Return to the diabetes clinic", "12 January 2027"),
            _inst("i2", "test", "Get a fasting blood sugar test before that visit", "before that visit"),
            _inst("i3", "medication", "Metformin 500 mg", "twice daily"),
            _inst("i4", "activity", "Walk for 30 minutes", "on most days"),
        ],
        plan=Plan(
            tasks=[
                _task("Diabetes clinic", ["i1"], due="12 January 2027"),
                _task("Blood sugar test", ["i2"], due="before that visit"),
                _task("Metformin", ["i3"], due="twice daily"),
                _task("Walk", ["i4"], due="on most days"),
            ],
            timeline=[],
        ),
    )
    updated, enriched = prioritize_plan(state)
    assert [(item.task_title, item.when) for item in updated.timeline] == [
        ("Blood sugar test", "before that visit"),
        ("Diabetes clinic", "12 January 2027"),
    ]
    _, recurring = build_timeline_and_recurring(enriched, {i.id: i for i in state.instructions})
    assert [item.task_title for item in recurring] == ["Metformin", "Walk"]


def test_high_risk_med_and_prerequisite_lab_boosted():
    state = AgentState(
        profile=PatientProfile(),
        documents=[],
        instructions=[
            _inst("i1", "follow_up", "Visit diabetes clinic", "12 January 2027"),
            _inst("i2", "test", "Get fasting blood sugar test before that visit", "before that visit"),
            _inst("i3", "medication", "Take Warfarin 5 mg", "once daily"),
        ],
        plan=Plan(
            tasks=[
                _task("Visit", ["i1"], due="12 January 2027"),
                _task("Lab", ["i2"], due="before that visit"),
                _task("Warfarin", ["i3"], due="once daily"),
            ],
            timeline=[],
        ),
    )
    updated, enriched = prioritize_plan(state)
    assert [t.title for t in updated.tasks] == ["Warfarin", "Lab", "Visit"]
    assert enriched[0].priority_level == PriorityLevel.critical
    assert enriched[1].date_precision == DatePrecision.relative
    assert any("prerequisite" in enriched[1].priority_reason for _ in [0])


def test_conflict_marks_requires_review_and_escalation():
    state = AgentState(
        profile=PatientProfile(),
        documents=[],
        instructions=[_inst("i1", "activity", "Walk slowly")],
        conflicts=[Conflict(instruction_ids=["i1"], description="Conflict on activity")],
        plan=Plan(tasks=[_task("Walk", ["i1"])], timeline=[]),
    )
    updated, enriched = prioritize_plan(state)
    assert updated.tasks[0].priority == "high"
    assert enriched[0].requires_review is True
    assert enriched[0].escalation_flag is True


def test_from_now_on_does_not_get_urgent_boost_and_timeline_sorts_chronologically():
    state = AgentState(
        profile=PatientProfile(),
        documents=[],
        instructions=[
            _inst("i1", "diet", "Avoid sweets from now on", "from now on"),
            _inst("i2", "follow_up", "Visit cardiology", "20 January 2027"),
            _inst("i3", "follow_up", "Visit primary care", "10 January 2027"),
        ],
        plan=Plan(
            tasks=[
                _task("Sweets", ["i1"], due="from now on", priority="high"),
                _task("Cardiology", ["i2"], due="20 January 2027"),
                _task("Primary care", ["i3"], due="10 January 2027"),
            ],
            timeline=[],
        ),
    )
    updated, enriched = prioritize_plan(state)
    sweets = next(e for e in enriched if e.task.title == "Sweets")
    assert sweets.priority_level == PriorityLevel.low
    # Chronological timeline order: 10 Jan before 20 Jan; ongoing lifestyle ("from now on") separated out.
    assert [item.task_title for item in updated.timeline] == ["Primary care", "Cardiology"]


def test_ordinal_dates_hyphenated_schedule_and_morning_appointment():
    from datetime import date
    from workflow.prioritizer import build_timeline_and_recurring, parse_timeline_date

    assert parse_timeline_date("12th January 2027") == date(2027, 1, 12)
    assert parse_timeline_date("January 12th, 2027") == date(2027, 1, 12)
    assert classify_date_precision("12th January 2027") == DatePrecision.exact

    state = AgentState(
        profile=PatientProfile(),
        documents=[],
        instructions=[
            _inst("i1", "follow_up", "See clinic", "morning"),
            _inst("i2", "medication", "Take Metformin 500 mg", "twice-daily"),
        ],
        plan=Plan(
            tasks=[
                _task("Clinic", ["i1"], due="morning"),
                _task("Metformin", ["i2"], due="twice-daily"),
            ],
            timeline=[],
        ),
    )
    updated, enriched = prioritize_plan(state)
    _, recurring = build_timeline_and_recurring(enriched, {i.id: i for i in state.instructions})
    assert [item.task_title for item in updated.timeline] == ["Clinic"]
    assert [item.task_title for item in recurring] == ["Metformin"]
    med = next(e for e in enriched if e.task.title == "Metformin")
    assert "recurring daily schedule" in med.priority_reason
