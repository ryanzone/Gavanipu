"""Evaluation harness for Gavanipu care-plan completeness, priority, and safety."""
from pathlib import Path

__all__ = ["DEFAULT_CASES_FILE"]
DEFAULT_CASES_FILE = Path(__file__).parent / "cases" / "eval_cases.json"
