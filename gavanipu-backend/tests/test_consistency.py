from graph.state import AgentState
from schemas.care_plan import Instruction, Plan, Task
from schemas.patient import Document, PatientProfile
from workflow.consistency import analyze_consistency


def test_date_in_task_title_must_be_supported():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Visit the clinic soon.")],
        instructions=[Instruction(id="i1", type="follow_up", text="Visit the clinic", when="soon", source_doc="d1", quote="Visit the clinic soon.", ambiguity=None)],
        plan=Plan(tasks=[Task(title="Visit on 12 January 2027", description="Visit the clinic.", due="soon", priority="medium", instruction_ids=["i1"])], timeline=[]),
    )
    assert analyze_consistency(state).unsupported_dates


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
    assert "2027-01-05" in res.unsupported_dates[0]["invented_dates"]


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


def test_diet_prepositions_not_extracted_as_drug_conflicts():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Limit sodium to 2 g daily. Limit sugar to 25 g daily.")],
        instructions=[
            Instruction(id="i1", type="diet", text="Limit sodium to 2 g daily", when="daily", source_doc="d1", quote="Limit sodium to 2 g daily.", ambiguity=None),
            Instruction(id="i2", type="diet", text="Limit sugar to 25 g daily", when="daily", source_doc="d1", quote="Limit sugar to 25 g daily.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert res.contradictions == []


def test_different_doctors_on_different_dates_are_not_a_conflict():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="See Dr. Patel on 12 January 2027. See Dr. Khan on 20 January 2027.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="See Dr. Patel", when="12 January 2027", source_doc="d1", quote="See Dr. Patel on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="follow_up", text="See Dr. Khan", when="20 January 2027", source_doc="d1", quote="See Dr. Khan on 20 January 2027.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert res.contradictions == []


def test_warning_sign_immediately_does_not_trigger_scheduling_esc004():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Go to ER immediately for chest pain.")],
        instructions=[
            Instruction(id="i1", type="warning_sign", text="Go to ER for chest pain", when="immediately", source_doc="d1", quote="Go to ER immediately for chest pain.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[Task(title="ER Warning", description="Go to ER immediately for chest pain.", due="immediately", priority="high", instruction_ids=["i1"])],
            timeline=[],
        ),
    )
    res = analyze_consistency(state)
    assert res.relative_dates == []


def test_missing_hba1c_not_masked_by_other_lab_value():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Sodium 138. Review HbA1c at follow-up.")],
        instructions=[
            Instruction(id="i1", type="test", text="Review HbA1c", when=None, source_doc="d1", quote="Review HbA1c at follow-up.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert any(m["code"] == "ESC-003" and "hba1c" in m["message"].lower() for m in res.missing_info)


def test_negated_stop_agrees_with_continue_and_negated_nsaid_agrees_with_avoid():
    state = AgentState(
        profile=PatientProfile(),
        documents=[
            Document(id="d1", text="Do not stop Metformin 500 mg daily. Avoid NSAIDs."),
            Document(id="d2", text="Continue Metformin 500 mg daily. Do not take ibuprofen 400 mg."),
        ],
        instructions=[
            Instruction(id="i1", type="medication", text="Do not stop Metformin 500 mg", when="daily", source_doc="d1", quote="Do not stop Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Continue Metformin 500 mg", when="daily", source_doc="d2", quote="Continue Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i3", type="warning_sign", text="Avoid NSAIDs", when=None, source_doc="d1", quote="Avoid NSAIDs.", ambiguity=None),
            Instruction(id="i4", type="medication", text="Do not take ibuprofen 400 mg", when=None, source_doc="d2", quote="Do not take ibuprofen 400 mg.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert res.contradictions == []


def test_equivalent_dose_units_and_equivalent_date_formats_do_not_false_conflict():
    state = AgentState(
        profile=PatientProfile(),
        documents=[
            Document(id="d1", text="Take Metformin 0.5 g daily. Visit clinic on 12 January 2027."),
            Document(id="d2", text="Continue Metformin 500 mg daily."),
        ],
        instructions=[
            Instruction(id="i1", type="medication", text="Take Metformin 0.5 g", when="daily", source_doc="d1", quote="Take Metformin 0.5 g daily.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Continue Metformin 500 mg", when="daily", source_doc="d2", quote="Continue Metformin 500 mg daily.", ambiguity=None),
            Instruction(id="i3", type="follow_up", text="Visit clinic", when="12 January 2027", source_doc="d1", quote="Visit clinic on 12 January 2027.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Clinic", description="Visit clinic on January 12, 2027.", due="2027-01-12", priority="high", instruction_ids=["i3"]),
            ],
            timeline=[],
        ),
    )
    res = analyze_consistency(state)
    assert res.contradictions == []
    assert res.unsupported_dates == []


def test_doctors_with_same_first_initial_do_not_collide():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="See Dr. A. Patel on 12 January 2027. See Dr. A. Khan on 20 January 2027.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="See Dr. A. Patel", when="12 January 2027", source_doc="d1", quote="See Dr. A. Patel on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="follow_up", text="See Dr. A. Khan", when="20 January 2027", source_doc="d1", quote="See Dr. A. Khan on 20 January 2027.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert res.contradictions == []


def test_bare_doctor_verb_does_not_create_fake_doctor_key():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="See the doctor once on 12 January 2027. See the doctor again on 20 January 2027.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="See the doctor once", when="12 January 2027", source_doc="d1", quote="See the doctor once on 12 January 2027.", ambiguity=None),
            Instruction(id="i2", type="follow_up", text="See the doctor again", when="20 January 2027", source_doc="d1", quote="See the doctor again on 20 January 2027.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert any(c["kind"] == "followup_date_conflict" for c in res.contradictions)


def test_do_not_take_nsaids_and_labs_header_detected():
    state = AgentState(
        profile=PatientProfile(),
        documents=[
            Document(id="d1", text="Labs: HbA1c 8.1%\nDo not take NSAIDs."),
            Document(id="d2", text="Take ibuprofen 400 mg as needed."),
        ],
        instructions=[
            Instruction(id="i1", type="warning_sign", text="Do not take NSAIDs", when=None, source_doc="d1", quote="Do not take NSAIDs.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take ibuprofen 400 mg", when="as needed", source_doc="d2", quote="Take ibuprofen 400 mg as needed.", ambiguity=None),
        ],
        plan=Plan(tasks=[], timeline=[]),
    )
    res = analyze_consistency(state)
    assert any(c["kind"] == "drug_class_conflict" for c in res.contradictions)
    assert any(m["code"] == "ESC-003" and "hba1c" in m["message"].lower() for m in res.missing_info)


def test_clause_scoped_drug_polarity_and_comma_dose_take():
    # "Take aspirin 75 mg; do not take ibuprofen" must NOT turn aspirin negative.
    agree = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Take aspirin 75 mg daily; do not take ibuprofen. Continue aspirin 75 mg daily.")],
        instructions=[
            Instruction(id="i1", type="medication", text="Take aspirin 75 mg daily, do not take ibuprofen", when="daily", source_doc="d1", quote="Take aspirin 75 mg daily; do not take ibuprofen.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Continue aspirin 75 mg daily", when="daily", source_doc="d1", quote="Continue aspirin 75 mg daily.", ambiguity=None),
        ],
    )
    assert analyze_consistency(agree).contradictions == []

    # Comma-formatted dose in "Take 1,000 mg of aspirin" must clash with "Stop aspirin".
    comma_clash = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Stop aspirin."), Document(id="d2", text="Take 1,000 mg of aspirin daily.")],
        instructions=[
            Instruction(id="i1", type="medication", text="Stop aspirin", when=None, source_doc="d1", quote="Stop aspirin.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Take 1,000 mg of aspirin daily", when="daily", source_doc="d2", quote="Take 1,000 mg of aspirin daily.", ambiguity=None),
        ],
    )
    assert any(c["kind"] == "medication_action_conflict" for c in analyze_consistency(comma_clash).contradictions)

    # "Stop smoking" in the same instruction must NOT suppress NSAID conflict for ibuprofen.
    nsaid = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Avoid NSAIDs. Stop smoking. Take ibuprofen 400 mg as needed.")],
        instructions=[
            Instruction(id="i1", type="warning_sign", text="Avoid NSAIDs", when=None, source_doc="d1", quote="Avoid NSAIDs.", ambiguity=None),
            Instruction(id="i2", type="medication", text="Stop smoking. Take ibuprofen 400 mg as needed.", when="as needed", source_doc="d1", quote="Stop smoking. Take ibuprofen 400 mg as needed.", ambiguity=None),
        ],
    )
    assert any(c["kind"] == "drug_class_conflict" for c in analyze_consistency(nsaid).contradictions)

    # Evidence must not duplicate the same instruction ID when repeated.
    ev = analyze_consistency(comma_clash).contradictions[0]["evidence"]
    assert ev.count("i1:") == 1 and ev.count("i2:") == 1


def test_nsaid_allergy_qualifiers_and_empty_results_and_egfr_inequality():
    for phrase in ("Avoid all NSAIDs.", "Do not take any NSAIDs.", "Allergies: Penicillin, NSAIDs."):
        st = AgentState(
            profile=PatientProfile(),
            documents=[Document(id="d1", text=phrase), Document(id="d2", text="Take ibuprofen 400 mg as needed.")],
            instructions=[
                Instruction(id="i1", type="warning_sign", text=phrase, when=None, source_doc="d1", quote=phrase, ambiguity=None),
                Instruction(id="i2", type="medication", text="Take ibuprofen 400 mg", when="as needed", source_doc="d2", quote="Take ibuprofen 400 mg as needed.", ambiguity=None),
            ],
        )
        assert any(c["kind"] == "drug_class_conflict" for c in analyze_consistency(st).contradictions), phrase

    # Document-level NSAID allergy even when not extracted as its own instruction.
    doc_allergy = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Allergies: NSAIDs. Take ibuprofen 400 mg as needed.")],
        instructions=[
            Instruction(id="i1", type="medication", text="Take ibuprofen 400 mg", when="as needed", source_doc="d1", quote="Take ibuprofen 400 mg as needed.", ambiguity=None),
        ],
    )
    assert any(c["kind"] == "drug_class_conflict" for c in analyze_consistency(doc_allergy).contradictions)

    # Negated allergy ("Allergies: not allergic to NSAIDs") must not conflict.
    neg_allergy = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Allergies: not allergic to NSAIDs. Take ibuprofen 400 mg as needed.")],
        instructions=[
            Instruction(id="i1", type="medication", text="Take ibuprofen 400 mg", when="as needed", source_doc="d1", quote="Take ibuprofen 400 mg as needed.", ambiguity=None),
        ],
    )
    assert analyze_consistency(neg_allergy).contradictions == []

    # "Results: none. ..." must not raise ESC-003, and "eGFR >60" counts as recorded.
    no_res = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Results: none. Return to clinic on 12 January 2027.")],
        instructions=[Instruction(id="i1", type="follow_up", text="Return to clinic", when="12 January 2027", source_doc="d1", quote="Return to clinic on 12 January 2027.", ambiguity=None)],
    )
    assert not any(m["code"] == "ESC-003" for m in analyze_consistency(no_res).missing_info)

    egfr = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="eGFR >60\nReview eGFR.")],
        instructions=[Instruction(id="i1", type="test", text="Review eGFR", when=None, source_doc="d1", quote="Review eGFR.", ambiguity=None)],
    )
    assert not any(m["code"] == "ESC-003" for m in analyze_consistency(egfr).missing_info)
