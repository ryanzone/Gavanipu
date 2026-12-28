"""CLI runner for Gavanipu care-plan and safety evaluation.

Usage (from gavanipu-backend/):
  python -m eval.run_eval --offline
  python -m eval.run_eval --live --report-dir eval/reports
"""
import argparse
import sys
from pathlib import Path

from eval import DEFAULT_CASES_FILE
from eval.evaluator import evaluate_cases, load_cases
from schemas.patient import PatientProfile


def _run_live(cases_path: Path, report_dir: Path | None, limit: int | None = None) -> int:
    from eval.live_accuracy import compare_result_to_case, summarize_live_scores
    from pipeline import run_pipeline

    cases = load_cases(cases_path)
    if limit is not None and limit > 0:
        cases = cases[:limit]

    scores = []
    for case in cases:
        result = run_pipeline(case.documents, case.profile or PatientProfile())
        scores.append(compare_result_to_case(case, result))

    summary = summarize_live_scores(scores)
    output = summary.to_markdown()
    print(output)
    if report_dir:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "latest_live_eval.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        (report_dir / "latest_live_eval.md").write_text(output, encoding="utf-8")
    return 0 if summary.completed_cases == summary.total_cases and summary.total_cases else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Gavanipu safety and care-plan rules.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_FILE, help="Path to eval cases JSON.")
    parser.add_argument("--live", action="store_true", help="Run full pipeline against configured LLM (LM Studio recommended; Groq free tier is limited).")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of cases to run in --live mode.")
    parser.add_argument("--offline", action="store_true", help="Run deterministic offline evaluation (default).")
    parser.add_argument("--report-dir", type=Path, default=None, help="Directory to write JSON and Markdown scorecards.")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")

    if args.live:
        return _run_live(args.cases, args.report_dir, limit=args.limit)

    cases = load_cases(args.cases)
    summary = evaluate_cases(cases, mode="offline")
    md = summary.to_markdown()
    print(md)

    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        (args.report_dir / "latest_offline_eval.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        (args.report_dir / "latest_offline_eval.md").write_text(md, encoding="utf-8")

    return 0 if summary.passed_cases == summary.total_cases else 1


if __name__ == "__main__":
    sys.exit(main())
