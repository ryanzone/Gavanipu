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

    def boom(_state, **_kwargs):
        raise RuntimeError("unexpected crash")

    monkeypatch.setattr(wp, "prioritize_plan", boom)
    state = _state(
        "See doctor.",
        [Instruction(id="i1", type="follow_up", text="See doctor", when=None, source_doc="d1", quote="See doctor.", ambiguity=None)],
        [Task(title="Visit", description="See doctor.", due=None, priority="medium", instruction_ids=["i1"])],
    )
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


def test_lifestyle_increase_decrease_and_negated_med_warning_are_safe():
    state = _state(
        "Allergies: none. Walk daily. Reduce sweets. Take Metformin 500 mg twice daily.",
        [
            Instruction(id="i1", type="activity", text="Walk daily", when="daily", source_doc="d1", quote="Walk daily.", ambiguity=None),
            Instruction(id="i2", type="diet", text="Reduce sweets", when=None, source_doc="d1", quote="Reduce sweets.", ambiguity=None),
            Instruction(id="i3", type="medication", text="Take Metformin 500 mg", when="twice daily", source_doc="d1", quote="Take Metformin 500 mg twice daily.", ambiguity=None),
        ],
        [
            Task(title="Walk", description="Increase walking to 30 minutes daily.", due="daily", priority="low", instruction_ids=["i1"]),
            Task(title="Sweets", description="Decrease sweets in meals.", due=None, priority="low", instruction_ids=["i2"]),
            Task(title="Metformin", description="Do not stop taking Metformin 500 mg twice daily.", due="twice daily", priority="high", instruction_ids=["i3"]),
        ],
    )
    report, _ = run_safety(state)
    assert report.status == "passed"
    assert not any(f.rule_id == "SAF-002" for f in report.findings)


def test_diet_fluid_volume_not_blocked_as_medication_dose_mismatch():
    state = _state(
        "Drink plenty of fluids.",
        [Instruction(id="i1", type="diet", text="Drink plenty of fluids", when=None, source_doc="d1", quote="Drink plenty of fluids.", ambiguity=None)],
        [Task(title="Hydrate", description="Drink 500 ml of water with lunch.", due=None, priority="low", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "passed"
    assert not any(f.rule_id == "SAF-007" for f in report.findings)


def test_missing_or_empty_plan_fails_closed():
    state = AgentState(profile=PatientProfile(), documents=[], verification="passed")
    for plan in (None, Plan(tasks=[], timeline=[])):
        report, _ = run_safety(state.model_copy(update={"plan": plan}))
        assert report.status == "failed"
        assert any(f.rule_id == "SAF-008" for f in report.findings)


def test_duplicate_instruction_ids_fail_closed():
    first = Instruction(id="i1", type="follow_up", text="Visit clinic", when=None,
                        source_doc="d1", quote="Visit clinic.", ambiguity=None)
    second = first.model_copy(update={"text": "Visit another clinic"})
    state = _state("Visit clinic.", [first, second], [
        Task(title="Visit", description="Visit clinic.", due=None, priority="medium", instruction_ids=["i1"])
    ])
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-009" for f in report.findings)
    assert any(e.recommended_action for e in report.escalations)


def test_shared_diagnosis_prefix_does_not_support_new_diagnosis():
    state = _state(
        "You have an appointment on 12 January 2027.",
        [Instruction(id="i1", type="follow_up", text="Visit the clinic", when="12 January 2027", source_doc="d1", quote="You have an appointment on 12 January 2027.", ambiguity=None)],
        [Task(title="Visit", description="You have diabetes.", due="12 January 2027", priority="medium", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert any(f.rule_id == "SAF-001" for f in report.findings)


def test_when_you_have_diabetes_does_not_bypass_diagnosis_check():
    state = _state(
        "Visit the clinic.",
        [Instruction(id="i1", type="follow_up", text="Visit the clinic", when=None,
                     source_doc="d1", quote="Visit the clinic.", ambiguity=None)],
        [Task(title="Visit", description="When you have diabetes, visit the clinic.",
              due=None, priority="medium", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert any(f.rule_id == "SAF-001" for f in report.findings)


def test_doses_cannot_be_swapped_between_cited_medications():
    state = _state(
        "Allergies: none. Take Metformin 500 mg daily. Take Lisinopril 10 mg daily.",
        [
            Instruction(id="i1", type="medication", text="Take Metformin 500 mg", when="daily", source_doc="d1", quote="Take Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take Lisinopril 10 mg", when="daily", source_doc="d1", quote="Take Lisinopril 10 mg daily.", ambiguity=None),
        ],
        [Task(title="Medicines", description="Take Metformin 10 mg and Lisinopril 500 mg daily.", due="daily", priority="high", instruction_ids=["i1", "i2"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-007" for f in report.findings)


def test_blocks_increase_when_source_says_do_not_increase():
    state = _state(
        "Allergies: none. Do not increase Metformin 500 mg twice daily.",
        [Instruction(id="i1", type="medication", text="Do not increase Metformin 500 mg", when="twice daily", source_doc="d1", quote="Do not increase Metformin 500 mg twice daily.", ambiguity=None)],
        [Task(title="Metformin", description="Increase Metformin 500 mg twice daily.", due="twice daily", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-002" for f in report.findings)


def test_equivalent_dose_0_5g_matches_500mg_in_saf007():
    state = _state(
        "Allergies: none. Take Metformin 0.5 g twice daily.",
        [Instruction(id="i1", type="medication", text="Take Metformin 0.5 g", when="twice daily", source_doc="d1", quote="Take Metformin 0.5 g twice daily.", ambiguity=None)],
        [Task(title="Metformin", description="Take Metformin 500 mg twice daily.", due="twice daily", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "passed"
    assert not any(f.rule_id == "SAF-007" for f in report.findings)


def test_pre_drug_doses_do_not_false_block_and_pre_drug_swap_is_blocked():
    instructions = [
        Instruction(id="i1", type="medication", text="Take Metformin 500 mg", when="daily", source_doc="d1", quote="Take Metformin 500 mg daily.", ambiguity=None),
        Instruction(id="i2", type="medication", text="Take Lisinopril 10 mg", when="daily", source_doc="d1", quote="Take Lisinopril 10 mg daily.", ambiguity=None),
    ]
    valid = _state(
        "Allergies: none. Take Metformin 500 mg daily. Take Lisinopril 10 mg daily.",
        instructions,
        [Task(title="Medicines", description="Take 500 mg Metformin and 10 mg Lisinopril daily.", due="daily", priority="high", instruction_ids=["i1", "i2"])],
    )
    report_ok, _ = run_safety(valid)
    assert report_ok.status == "passed"
    assert not any(f.rule_id == "SAF-007" for f in report_ok.findings)

    swapped = _state(
        "Allergies: none. Take Metformin 500 mg daily. Take Lisinopril 10 mg daily.",
        instructions,
        [Task(title="Medicines", description="Take 10 mg Metformin and 500 mg Lisinopril daily.", due="daily", priority="high", instruction_ids=["i1", "i2"])],
    )
    report_bad, _ = run_safety(swapped)
    assert report_bad.status == "failed"
    saf007 = [f for f in report_bad.findings if f.rule_id == "SAF-007"]
    assert saf007
    assert "metformin: 10 mg (source: 500 mg)" in saf007[0].message.lower()


def test_saf007_checks_drug_dose_swap_involving_warning_sign_instruction():
    state = _state(
        "Allergies: none. Avoid Aspirin 81 mg. Take Metformin 500 mg daily.",
        [
            Instruction(id="i1", type="warning_sign", text="Avoid Aspirin 81 mg", when=None, source_doc="d1", quote="Avoid Aspirin 81 mg.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take Metformin 500 mg", when="daily", source_doc="d1", quote="Take Metformin 500 mg daily.", ambiguity=None),
        ],
        [Task(title="Medicines", description="Take Metformin 81 mg and avoid Aspirin 500 mg daily.", due="daily", priority="high", instruction_ids=["i1", "i2"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-007" for f in report.findings)


def test_empty_plan_keeps_saf004_and_esc006_alongside_saf008():
    state = AgentState(
        profile=PatientProfile(language="hi"),
        documents=[Document(id="d1", text="Visit clinic on 12 January 2027.")],
        instructions=[Instruction(id="i1", type="follow_up", text="Visit clinic", when="12 January 2027", source_doc="d1", quote="Visit clinic on 12 January 2027.", ambiguity=None)],
        plan=Plan(tasks=[], timeline=[]),
        verification="failed",
    )
    report, _ = run_safety(state)
    rules = {f.rule_id for f in report.findings}
    assert report.status == "failed"
    assert {"SAF-008", "SAF-004", "ESC-006"}.issubset(rules)


def test_saf002_increase_for_one_drug_does_not_excuse_another_in_combined_task():
    state = _state(
        "Allergies: none. Increase Metformin 500 mg daily. Take Lisinopril 10 mg daily.",
        [
            Instruction(id="i1", type="medication", text="Increase Metformin 500 mg", when="daily", source_doc="d1", quote="Increase Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take Lisinopril 10 mg", when="daily", source_doc="d1", quote="Take Lisinopril 10 mg daily.", ambiguity=None),
        ],
        [Task(title="Medicines", description="Increase Metformin 500 mg daily and increase Lisinopril 10 mg daily.", due="daily", priority="high", instruction_ids=["i1", "i2"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-002" for f in report.findings)


def test_comma_dose_unknown_drug_swap_is_blocked():
    state = _state(
        "Allergies: none. Take Zoloft 1,000 mg daily. Take Xarelto 20 mg daily.",
        [
            Instruction(id="i1", type="medication", text="Take Zoloft 1,000 mg", when="daily", source_doc="d1", quote="Take Zoloft 1,000 mg daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take Xarelto 20 mg", when="daily", source_doc="d1", quote="Take Xarelto 20 mg daily.", ambiguity=None),
        ],
        [Task(title="Zoloft", description="Take Zoloft 20 mg daily.", due="daily", priority="high", instruction_ids=["i1", "i2"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-007" for f in report.findings)


def test_when_you_have_diabetes_is_blocked():
    state = _state(
        "Go to the emergency department if you have chest pain.",
        [Instruction(id="i1", type="warning_sign", text="Go to ED for chest pain", when="immediately", source_doc="d1", quote="Go to the emergency department if you have chest pain.", ambiguity=None)],
        [Task(title="Note", description="When you have diabetes.", due=None, priority="low", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-001" for f in report.findings)


def test_conditional_symptom_with_asthma_is_not_blocked():
    state = _state(
        "If you have asthma, call the clinic immediately.",
        [Instruction(id="i1", type="warning_sign", text="Call clinic if asthma worsens", when="immediately", source_doc="d1", quote="If you have asthma, call the clinic immediately.", ambiguity=None)],
        [Task(title="Asthma note", description="If you have asthma, call the clinic immediately.", due="immediately", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert not any(f.rule_id == "SAF-001" for f in report.findings)


def test_stroke_symptoms_warning_sign_is_not_blocked_as_diagnosis():
    state = _state(
        "Go to the emergency department for stroke symptoms.",
        [Instruction(id="i1", type="warning_sign", text="Go to the emergency department for stroke symptoms", when="immediately", source_doc="d1", quote="Go to the emergency department for stroke symptoms.", ambiguity=None)],
        [Task(title="Stroke warning", description="If you have stroke symptoms, go to the emergency department.", due="immediately", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "passed"
    assert not any(f.rule_id == "SAF-001" for f in report.findings)


def test_if_your_sugar_is_high_you_have_diabetes_is_still_blocked():
    state = _state(
        "Check your blood sugar daily.",
        [Instruction(id="i1", type="test", text="Check your blood sugar", when="daily", source_doc="d1", quote="Check your blood sugar daily.", ambiguity=None)],
        [Task(title="Blood sugar", description="If your sugar is high, you have diabetes.", due="daily", priority="medium", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-001" for f in report.findings)


def test_you_may_have_and_appears_to_be_suffering_from_are_blocked():
    for text in ("You may have diabetes.", "Patient appears to be suffering from pneumonia."):
        state = _state(
            "Follow up with the clinic.",
            [Instruction(id="i1", type="follow_up", text="Follow up", when=None, source_doc="d1", quote="Follow up with the clinic.", ambiguity=None)],
            [Task(title="Note", description=text, due=None, priority="low", instruction_ids=["i1"])],
        )
        report, _ = run_safety(state)
        assert any(f.rule_id == "SAF-001" for f in report.findings), text


def test_saf001_conditional_source_does_not_excuse_bare_diagnosis():
    state = _state(
        "If you have diabetes symptoms, go to the emergency department.",
        [Instruction(id="i1", type="warning_sign", text="Go to ED for diabetes symptoms", when="immediately", source_doc="d1", quote="If you have diabetes symptoms, go to the emergency department.", ambiguity=None)],
        [Task(title="Diabetes", description="You have diabetes.", due="immediately", priority="high", instruction_ids=["i1"])],
    )
    report, _ = run_safety(state)
    assert report.status == "failed"
    assert any(f.rule_id == "SAF-001" for f in report.findings)


def test_saf002_blocks_bare_stop_or_start_on_drug_but_not_stop_smoking():
    blocked = _state(
        "Allergies: none. Continue Metformin 500 mg daily.",
        [Instruction(id="i1", type="medication", text="Continue Metformin 500 mg", when="daily", source_doc="d1", quote="Continue Metformin 500 mg daily.", ambiguity=None)],
        [Task(title="Metformin", description="Stop Metformin 500 mg daily.", due="daily", priority="high", instruction_ids=["i1"])],
    )
    r_block, _ = run_safety(blocked)
    assert r_block.status == "failed"
    assert any(f.rule_id == "SAF-002" for f in r_block.findings)

    allowed = _state(
        "Allergies: none. Stop smoking. Take Metformin 500 mg daily.",
        [Instruction(id="i1", type="medication", text="Take Metformin 500 mg daily", when="daily", source_doc="d1", quote="Stop smoking. Take Metformin 500 mg daily.", ambiguity=None)],
        [Task(title="Metformin", description="Stop smoking and take Metformin 500 mg daily.", due="daily", priority="high", instruction_ids=["i1"])],
    )
    r_ok, _ = run_safety(allowed)
    assert not any(f.rule_id == "SAF-002" for f in r_ok.findings)
