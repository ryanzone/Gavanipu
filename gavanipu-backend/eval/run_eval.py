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


def _run_live(cases_path: Path, report_dir: Path | None) -> int:
    from pipeline import run_pipeline

    cases = load_cases(cases_path)
    lines = ["# Gavanipu Live Pipeline Smoke Eval", ""]
    for case in cases:
        result = run_pipeline(case.documents, case.profile or PatientProfile())
        lines.append(f"## `{case.id}` — {case.title}")
        lines.append(f"- Status: `{result.status}`")
        lines.append(f"- Tasks: {len(result.tasks)}, Flags: {len(result.flags)}")
        for flag in result.flags:
            lines.append(f"  - {flag}")
        lines.append("")
    output = "\n".join(lines)
    print(output)
    if report_dir:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "latest_live_eval.md").write_text(output, encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Gavanipu safety and care-plan rules.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_FILE, help="Path to eval cases JSON.")
    parser.add_argument("--live", action="store_true", help="Run full pipeline against configured LLM (GroqCloud/LM Studio).")
    parser.add_argument("--offline", action="store_true", help="Run deterministic offline evaluation (default).")
    parser.add_argument("--report-dir", type=Path, default=None, help="Directory to write JSON and Markdown scorecards.")
    args = parser.parse_args()

    if args.live:
        return _run_live(args.cases, args.report_dir)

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
