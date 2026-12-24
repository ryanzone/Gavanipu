from eval import DEFAULT_CASES_FILE
from eval.evaluator import evaluate_case, evaluate_cases, load_cases


def test_all_eval_cases_pass_offline():
    cases = load_cases(DEFAULT_CASES_FILE)
    assert len(cases) == 20
    summary = evaluate_cases(cases, mode="offline")
    assert summary.passed_cases == summary.total_cases, summary.to_markdown()
    assert summary.safety_blocker_recall == 1.0
    assert summary.safety_false_positive_rate == 0.0
    assert summary.critical_tier_recall == 1.0
    assert summary.contradiction_recall == 1.0
    assert summary.missing_info_recall == 1.0
    assert summary.date_hallucination_recall == 1.0
    assert summary.admin_scope_block_recall == 1.0


def test_grounding_metric_rejects_quotes_missing_from_source():
    case = load_cases(DEFAULT_CASES_FILE)[0]
    altered = case.instructions[0].model_copy(update={"quote": "Text absent from the document."})
    case = case.model_copy(update={"instructions": [altered, *case.instructions[1:]]})
    result, _ = evaluate_case(case)
    assert result.source_grounding_rate == 0.0
    assert result.instruction_coverage == 0.0
