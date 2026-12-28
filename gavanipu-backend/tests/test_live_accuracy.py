from eval import DEFAULT_CASES_FILE
from eval.evaluator import load_cases
from eval.live_accuracy import compare_result_to_case, summarize_live_scores
from schemas.care_plan import Instruction, Task, TimelineItem
from workflow.contracts import SafetyReport, WorkflowCarePlanResult


def test_compare_result_to_case_scores_exact_and_missing_items():
    cases = load_cases(DEFAULT_CASES_FILE)
    e02 = next(c for c in cases if c.id == "E02")

    perfect = WorkflowCarePlanResult(
        status="verified",
        instructions=e02.instructions,
        tasks=e02.plan.tasks,
        timeline=[
            TimelineItem(when="before that visit", task_title="Fasting blood sugar test"),
            TimelineItem(when="12 January 2027", task_title="Diabetes clinic follow-up"),
        ],
        flags=[],
        trace=[],
        safety_report=SafetyReport(status="passed"),
    )
    score = compare_result_to_case(e02, perfect)
    assert score.instruction_recall == 1.0
    assert score.dose_accuracy == 1.0
    assert score.frequency_accuracy == 1.0
    assert score.date_accuracy == 1.0
    assert score.safety_match is True

    # Drop dose, frequency, and date from a degraded model output.
    degraded = WorkflowCarePlanResult(
        status="needs_review",
        instructions=[
            Instruction(
                id="i1",
                type="medication",
                text="Take Metformin",
                when=None,
                source_doc="d1",
                quote="Metformin",
                ambiguity=None,
            )
        ],
        tasks=[
            Task(title="Take Metformin", description="Take Metformin.", due=None, priority="high", instruction_ids=["i1"])
        ],
        timeline=[],
        flags=["missing details"],
        trace=[],
        safety_report=SafetyReport(status="failed"),
    )
    bad = compare_result_to_case(e02, degraded)
    assert bad.instruction_recall < 1.0
    assert bad.dose_accuracy == 0.0
    assert bad.frequency_accuracy == 0.0
    assert bad.date_accuracy == 0.0
    assert bad.safety_match is False

    summary = summarize_live_scores([score, bad])
    md = summary.to_markdown()
    assert "Live Model Accuracy Scorecard" in md
    assert "| Doses |" in md
    assert "Recall | Precision | F1 / Score" in md


def test_swapped_doses_do_not_count_as_correct():
    case = next(c for c in load_cases(DEFAULT_CASES_FILE) if c.id == "E19")
    swapped = [
        case.instructions[0].model_copy(update={"text": "Take Metformin 10 mg", "quote": "Take Metformin 10 mg daily."}),
        case.instructions[1].model_copy(update={"text": "Take Lisinopril 500 mg", "quote": "Take Lisinopril 500 mg daily."}),
    ]
    result = WorkflowCarePlanResult(status="needs_review", instructions=swapped, tasks=[],
                                    timeline=[], flags=[], trace=[])
    score = compare_result_to_case(case, result)
    assert score.instruction_recall == 1.0
    assert score.dose_accuracy == 0.0


def test_incomplete_live_run_does_not_inflate_averages():
    case = load_cases(DEFAULT_CASES_FILE)[0]
    result = WorkflowCarePlanResult(status="needs_review", instructions=[], tasks=[],
                                    timeline=[], flags=["Model unavailable"], trace=[])
    score = compare_result_to_case(case, result)
    summary = summarize_live_scores([score])
    assert not score.execution_complete
    assert summary.total_cases == 1
    assert summary.completed_cases == 0
    assert summary.avg_dose_accuracy == 0


def test_extra_hallucinated_instruction_penalizes_precision_and_f1():
    cases = load_cases(DEFAULT_CASES_FILE)
    e02 = next(c for c in cases if c.id == "E02")
    invented = Instruction(
        id="i99",
        type="medication",
        text="Take Warfarin 10 mg twice daily on 9 March 2027",
        when="twice daily on 9 March 2027",
        source_doc="d1",
        quote="Take Warfarin 10 mg twice daily on 9 March 2027.",
        ambiguity=None,
    )
    result = WorkflowCarePlanResult(
        status="verified",
        instructions=[*e02.instructions, invented],
        tasks=e02.plan.tasks,
        timeline=[],
        flags=[],
        trace=[],
        safety_report=SafetyReport(status="passed"),
    )
    score = compare_result_to_case(e02, result)
    assert score.instruction_recall == 1.0
    assert score.instruction_precision < 1.0
    assert score.instruction_f1 < 1.0
    assert score.dose_recall == 1.0
    assert score.dose_precision < 1.0
    assert score.dose_accuracy < 1.0
    assert score.frequency_recall == 1.0
    assert score.frequency_precision < 1.0
    assert score.frequency_accuracy < 1.0
    assert score.date_recall == 1.0
    assert score.date_precision < 1.0
    assert score.date_accuracy < 1.0
    assert score.extra_instructions == [invented.text]
    assert any("10 mg" in d for d in score.extra_doses)
    assert any("twice_daily" in f for f in score.extra_frequencies)
    assert any("2027-03-09" in dt for dt in score.extra_dates)


def test_plan_injected_cases_excluded_from_live_safety_match_rate():
    cases = load_cases(DEFAULT_CASES_FILE)
    e01 = next(c for c in cases if c.id == "E01")  # document-level: passed
    e03 = next(c for c in cases if c.id == "E03")  # plan-injected: failed offline
    assert e01.expected.safety_from_documents is True
    assert e03.expected.safety_from_documents is False

    ok_res = WorkflowCarePlanResult(
        status="verified",
        instructions=e01.instructions,
        tasks=e01.plan.tasks,
        timeline=[],
        flags=[],
        trace=[],
        safety_report=SafetyReport(status="passed"),
    )
    e03_live = WorkflowCarePlanResult(
        status="verified",
        instructions=e03.instructions,
        tasks=e03.plan.tasks,
        timeline=[],
        flags=[],
        trace=[],
        safety_report=SafetyReport(status="passed"),
    )
    s1 = compare_result_to_case(e01, ok_res)
    s3 = compare_result_to_case(e03, e03_live)
    assert s1.safety_applicable is True
    assert s1.safety_match is True
    assert s3.safety_applicable is False
    assert s3.safety_match is None

    summary = summarize_live_scores([s1, s3])
    assert summary.safety_comparable_cases == 1
    assert summary.safety_skipped_plan_cases == 1
    assert summary.safety_match_rate == 1.0
    assert "n/a (plan-injected)" in summary.to_markdown()


def test_every_n_hours_and_task_only_hallucination_penalize_scores():
    cases = load_cases(DEFAULT_CASES_FILE)
    e02 = next(c for c in cases if c.id == "E02")

    # Swap twice_daily -> every 6 hours inside matched instruction.
    mod_insts = list(e02.instructions)
    mod_insts[0] = mod_insts[0].model_copy(update={"when": "every 6 hours"})
    res_q6h = WorkflowCarePlanResult(
        status="verified",
        instructions=mod_insts,
        tasks=e02.plan.tasks,
        timeline=[],
        flags=[],
        trace=[],
        safety_report=SafetyReport(status="passed"),
    )
    sc_q6h = compare_result_to_case(e02, res_q6h)
    assert any("twice_daily" in f for f in sc_q6h.missing_frequencies)
    assert any("every_6_hours" in f for f in sc_q6h.extra_frequencies)
    assert sc_q6h.frequency_precision < 1.0

    # Hallucinated task-only dose/frequency/date even when instructions are clean.
    extra_task = Task(
        title="Warfarin",
        description="Take Warfarin 10 mg four times daily on 9 March 2027.",
        due="9 March 2027",
        priority="high",
        instruction_ids=["i1"],
    )
    res_task = WorkflowCarePlanResult(
        status="verified",
        instructions=e02.instructions,
        tasks=[*e02.plan.tasks, extra_task],
        timeline=[],
        flags=[],
        trace=[],
        safety_report=SafetyReport(status="passed"),
    )
    sc_task = compare_result_to_case(e02, res_task)
    assert sc_task.dose_precision < 1.0
    assert sc_task.frequency_precision < 1.0
    assert sc_task.date_precision < 1.0
    assert any("10 mg" in d for d in sc_task.extra_doses)
    assert any("four_times_daily" in f for f in sc_task.extra_frequencies)
    assert any("2027-03-09" in dt for dt in sc_task.extra_dates)


def test_monthly_every_other_day_and_limit_validation():
    import subprocess, sys
    from eval.live_accuracy import _extract_frequencies

    assert _extract_frequencies("every other day") == {"every_other_day"}
    assert _extract_frequencies("once monthly") == {"once_monthly"}
    assert _extract_frequencies("twice weekly") == {"twice_weekly"}

    # --limit 0 must fail cleanly rather than running all cases.
    proc = subprocess.run(
        [sys.executable, "-m", "eval.run_eval", "--live", "--limit", "0"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "--limit must be at least 1" in proc.stderr
