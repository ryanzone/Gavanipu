"""Compares real model pipeline output against expected instructions, doses, frequencies, and dates."""
import re
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from eval.evaluator import EvalCase
from schemas.care_plan import CarePlanResult
from workflow.consistency import canonical_dose_key, extract_doses, extract_drug_names
from workflow.prioritizer import EXACT_DATE_RE, RELATIVE_DATE_RE, parse_timeline_date

_FREQ_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("three_times_daily", re.compile(r"\b(?:three\s+times?\s+(?:a\s+day|daily|per\s+day)|3\s+times?\s+(?:a\s+day|daily|per\s+day)|tid)\b", re.IGNORECASE)),
    ("twice_daily", re.compile(r"\b(?:twice[\s-]+daily|two\s+times?\s+(?:a\s+day|daily|per\s+day)|2\s+times?\s+(?:a\s+day|daily|per\s+day)|twice\s+every\s+day|bid)\b", re.IGNORECASE)),
    ("once_weekly", re.compile(r"\b(?:once\s+(?:a\s+week|weekly)|every\s+week|weekly)\b", re.IGNORECASE)),
    ("once_daily", re.compile(r"\b(?:once[\s-]+daily|once\s+a\s+day|every\s+day|daily)\b", re.IGNORECASE)),
    ("as_needed", re.compile(r"\b(?:as\s+needed|prn)\b", re.IGNORECASE)),
    ("on_most_days", re.compile(r"\bon\s+most\s+days\b", re.IGNORECASE)),
]


def _extract_frequencies(text: str) -> set[str]:
    found: set[str] = set()
    for label, pattern in _FREQ_PATTERNS:
        if pattern.search(text):
            # Don't double-count "twice daily" / "three times daily" as "once_daily".
            if label == "once_daily" and ({"twice_daily", "three_times_daily"} & found):
                continue
            found.add(label)
    return found


def _extract_expected_and_actual_dates(text: str) -> set[str]:
    dates: set[str] = set()
    for match in EXACT_DATE_RE.finditer(text):
        parsed = parse_timeline_date(match.group(0))
        dates.add(parsed.isoformat() if parsed else re.sub(r"[\s,]+", " ", match.group(0).strip().lower()))
    for match in RELATIVE_DATE_RE.finditer(text):
        dates.add(re.sub(r"\s+", " ", match.group(0).strip().lower()))
    return dates


def _ratio(num: int, den: int) -> float:
    return 1.0 if den == 0 else num / den


def _instruction_pairs(expected, actual):
    """Match instructions once by type and shared content, preserving drug identity."""
    candidates = []
    for ei, exp in enumerate(expected):
        exp_drugs = extract_drug_names(exp.text)
        exp_words = set(re.findall(r"[a-z]+", exp.text.lower()))
        for ai, got in enumerate(actual):
            if exp.type != got.type:
                continue
            got_drugs = extract_drug_names(got.text)
            if exp_drugs and not exp_drugs.intersection(got_drugs):
                continue
            got_words = set(re.findall(r"[a-z]+", got.text.lower()))
            overlap = len(exp_words & got_words)
            if overlap:
                candidates.append((-(overlap / len(exp_words | got_words)), ei, ai))
    pairs = {}
    used = set()
    for _, ei, ai in sorted(candidates):
        if ei not in pairs and ai not in used:
            pairs[ei] = actual[ai]
            used.add(ai)
    return pairs


class LiveCaseScore(BaseModel):
    case_id: str
    title: str
    result_status: str
    expected_safety: str
    actual_safety: str | None = None
    instruction_recall: float
    dose_accuracy: float
    frequency_accuracy: float
    date_accuracy: float
    safety_match: bool
    execution_complete: bool = True
    missing_doses: list[str] = Field(default_factory=list)
    missing_frequencies: list[str] = Field(default_factory=list)
    missing_dates: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class LiveAccuracySummary(BaseModel):
    generated_at: str
    total_cases: int
    completed_cases: int = 0
    avg_instruction_recall: float
    avg_dose_accuracy: float
    avg_frequency_accuracy: float
    avg_date_accuracy: float
    safety_match_rate: float
    results: list[LiveCaseScore]

    def to_markdown(self) -> str:
        lines = [
            "# Gavanipu Live Model Accuracy Scorecard",
            "",
            f"- Generated: `{self.generated_at}`",
            f"- Cases evaluated: **{self.total_cases}**",
            f"- Completed pipeline runs: **{self.completed_cases}**",
            "",
            "## Average Accuracy",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Instruction Recall | {self.avg_instruction_recall:.1%} |",
            f"| Dose Accuracy | {self.avg_dose_accuracy:.1%} |",
            f"| Frequency Accuracy | {self.avg_frequency_accuracy:.1%} |",
            f"| Date / Timing Accuracy | {self.avg_date_accuracy:.1%} |",
            f"| Safety Verdict Match | {self.safety_match_rate:.1%} |",
            "",
            "## Per-Case Results",
            "",
            "| Case | Status | Safety (got/exp) | Inst | Dose | Freq | Date | Notes |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in self.results:
            notes_parts = []
            if r.missing_doses:
                notes_parts.append("missing doses: " + ", ".join(r.missing_doses))
            if r.missing_frequencies:
                notes_parts.append("missing freq: " + ", ".join(r.missing_frequencies))
            if r.missing_dates:
                notes_parts.append("missing dates: " + ", ".join(r.missing_dates))
            notes = "; ".join(notes_parts) or "ok"
            lines.append(
                f"| `{r.case_id}` {r.title} | `{r.result_status}` | "
                f"{r.actual_safety}/{r.expected_safety} | "
                f"{r.instruction_recall:.0%} | {r.dose_accuracy:.0%} | "
                f"{r.frequency_accuracy:.0%} | {r.date_accuracy:.0%} | {notes} |"
            )
        return "\n".join(lines) + "\n"


def compare_result_to_case(case: EvalCase, result: CarePlanResult) -> LiveCaseScore:
    """Score a real pipeline CarePlanResult against an EvalCase's expected ground truth."""
    pairs = _instruction_pairs(case.instructions, result.instructions)
    matched_inst = len(pairs)
    missing_doses, missing_freqs, missing_dates = [], [], []
    dose_total = freq_total = date_total = 0
    for index, expected in enumerate(case.instructions):
        actual = pairs.get(index)
        expected_text = f"{expected.text} {expected.when or ''}"
        actual_text = f"{actual.text} {actual.when or ''}" if actual else ""
        expected_doses = {canonical_dose_key(d) for d in extract_doses(expected_text)}
        actual_doses = {canonical_dose_key(d) for d in extract_doses(actual_text)}
        expected_freqs = _extract_frequencies(expected_text)
        actual_freqs = _extract_frequencies(actual_text)
        expected_dates = _extract_expected_and_actual_dates(expected.when or "")
        actual_dates = _extract_expected_and_actual_dates(actual_text)
        dose_total += len(expected_doses)
        freq_total += len(expected_freqs)
        date_total += len(expected_dates)
        missing_doses.extend(f"{expected.id}: {a} {u}" for a, u in sorted(expected_doses - actual_doses))
        missing_freqs.extend(f"{expected.id}: {v}" for v in sorted(expected_freqs - actual_freqs))
        missing_dates.extend(f"{expected.id}: {v}" for v in sorted(expected_dates - actual_dates))
    dose_acc = _ratio(dose_total - len(missing_doses), dose_total)
    freq_acc = _ratio(freq_total - len(missing_freqs), freq_total)
    date_acc = _ratio(date_total - len(missing_dates), date_total)

    safety_report = getattr(result, "safety_report", None)
    actual_safety = safety_report.status if safety_report is not None else None
    safety_match = actual_safety == case.expected.safety_status

    return LiveCaseScore(
        case_id=case.id,
        title=case.title,
        result_status=result.status,
        expected_safety=case.expected.safety_status,
        actual_safety=actual_safety,
        instruction_recall=_ratio(matched_inst, len(case.instructions)),
        dose_accuracy=dose_acc,
        frequency_accuracy=freq_acc,
        date_accuracy=date_acc,
        safety_match=safety_match,
        execution_complete=safety_report is not None,
        missing_doses=missing_doses,
        missing_frequencies=missing_freqs,
        missing_dates=missing_dates,
        flags=list(result.flags),
    )


def summarize_live_scores(scores: list[LiveCaseScore]) -> LiveAccuracySummary:
    completed = [s for s in scores if s.execution_complete]
    n = len(completed)
    return LiveAccuracySummary(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        total_cases=len(scores),
        completed_cases=n,
        avg_instruction_recall=(sum(s.instruction_recall for s in completed) / n) if n else 0.0,
        avg_dose_accuracy=(sum(s.dose_accuracy for s in completed) / n) if n else 0.0,
        avg_frequency_accuracy=(sum(s.frequency_accuracy for s in completed) / n) if n else 0.0,
        avg_date_accuracy=(sum(s.date_accuracy for s in completed) / n) if n else 0.0,
        safety_match_rate=(sum(1 for s in completed if s.safety_match) / n) if n else 0.0,
        results=scores,
    )
