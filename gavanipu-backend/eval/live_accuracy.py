"""Compares real model pipeline output against expected instructions, doses, frequencies, and dates.

Counts both missing items (recall) and extra/invented items (precision) so
hallucinated instructions, doses, frequencies, or dates cannot inflate scores.
Safety verdict matching is computed only on document-level cases where the
expected safety status comes from the source documents rather than an injected
error in a pre-written offline plan.
"""
import re
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from eval.evaluator import EvalCase
from schemas.care_plan import CarePlanResult
from workflow.consistency import canonical_dose_key, extract_doses, extract_drug_names
from workflow.prioritizer import EXACT_DATE_RE, RELATIVE_DATE_RE, parse_timeline_date

_FREQ_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("four_times_daily", re.compile(r"\b(?:four\s+times?\s+(?:a\s+day|daily|per\s+day)|4\s+times?\s+(?:a\s+day|daily|per\s+day)|qid)\b", re.IGNORECASE)),
    ("three_times_daily", re.compile(r"\b(?:three\s+times?\s+(?:a\s+day|daily|per\s+day)|3\s+times?\s+(?:a\s+day|daily|per\s+day)|thrice\s+daily|tid)\b", re.IGNORECASE)),
    ("twice_daily", re.compile(r"\b(?:twice[\s-]+daily|two\s+times?\s+(?:a\s+day|daily|per\s+day)|2\s+times?\s+(?:a\s+day|daily|per\s+day)|twice\s+every\s+day|bid)\b", re.IGNORECASE)),
    ("three_times_weekly", re.compile(r"\b(?:three\s+times?|thrice|3\s+times?)[\s-]+(?:weekly|(?:a|per|each|every)\s+week)\b", re.IGNORECASE)),
    ("twice_weekly", re.compile(r"\b(?:twice|two\s+times?|2\s+times?)[\s-]+(?:weekly|(?:a|per|each|every)\s+week)\b", re.IGNORECASE)),
    ("once_weekly", re.compile(r"\b(?:once\s+(?:a|per|each|every)\s+week|every\s+week|weekly)\b", re.IGNORECASE)),
    ("once_monthly", re.compile(r"\b(?:once\s+(?:a|per|each|every)\s+month|every\s+month|monthly)\b", re.IGNORECASE)),
    ("every_other_day", re.compile(r"\bevery\s+other\s+day\b", re.IGNORECASE)),
    ("once_daily", re.compile(r"\b(?:once[\s-]+daily|once\s+(?:a|per|each|every)\s+day|every\s+(?:day|morning|evening|night)|daily)\b", re.IGNORECASE)),
    ("as_needed", re.compile(r"\b(?:as\s+needed|prn)\b", re.IGNORECASE)),
    ("on_most_days", re.compile(r"\bon\s+most\s+days\b", re.IGNORECASE)),
]
_EVERY_HOURS_RE = re.compile(r"\bevery\s+(\d+)\s*(?:hours?|hrs?)\b", re.IGNORECASE)


def _extract_frequencies(text: str) -> set[str]:
    found: set[str] = {f"every_{n}_hours" for n in _EVERY_HOURS_RE.findall(text)}
    for label, pattern in _FREQ_PATTERNS:
        if pattern.search(text):
            # Don't double-count "twice daily" / "three times daily" / "four times daily" as "once_daily".
            if label == "once_daily" and ({"twice_daily", "three_times_daily", "four_times_daily"} & found):
                continue
            if label == "once_weekly" and ({"twice_weekly", "three_times_weekly"} & found):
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


def _prf(matched: int, expected: int, actual: int) -> tuple[float, float, float]:
    """Return (recall, precision, f1), penalizing both missing and extra items."""
    if expected == 0 and actual == 0:
        return 1.0, 1.0, 1.0
    recall = 1.0 if expected == 0 else matched / expected
    precision = 1.0 if actual == 0 and expected == 0 else (matched / actual if actual > 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return recall, precision, f1


def _instruction_pairs(expected, actual) -> tuple[dict[int, object], set[int]]:
    """Match instructions once by type and shared content, preserving drug identity.

    Returns (expected_index -> actual_instruction, used_actual_indices).
    """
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
    used: set[int] = set()
    for _, ei, ai in sorted(candidates):
        if ei not in pairs and ai not in used:
            pairs[ei] = actual[ai]
            used.add(ai)
    return pairs, used


class LiveCaseScore(BaseModel):
    case_id: str
    title: str
    result_status: str
    expected_safety: str
    actual_safety: str | None = None
    safety_applicable: bool = True
    safety_match: bool | None = None
    execution_complete: bool = True
    instruction_recall: float
    instruction_precision: float = 1.0
    instruction_f1: float = 1.0
    dose_accuracy: float  # F1 (counts both missing and extra doses)
    dose_recall: float = 1.0
    dose_precision: float = 1.0
    frequency_accuracy: float  # F1 (counts both missing and extra frequencies)
    frequency_recall: float = 1.0
    frequency_precision: float = 1.0
    date_accuracy: float  # F1 (counts both missing and extra dates)
    date_recall: float = 1.0
    date_precision: float = 1.0
    extra_instructions: list[str] = Field(default_factory=list)
    missing_doses: list[str] = Field(default_factory=list)
    extra_doses: list[str] = Field(default_factory=list)
    missing_frequencies: list[str] = Field(default_factory=list)
    extra_frequencies: list[str] = Field(default_factory=list)
    missing_dates: list[str] = Field(default_factory=list)
    extra_dates: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class LiveAccuracySummary(BaseModel):
    generated_at: str
    total_cases: int
    completed_cases: int = 0
    safety_comparable_cases: int = 0
    safety_skipped_plan_cases: int = 0
    avg_instruction_recall: float
    avg_instruction_precision: float = 0.0
    avg_instruction_f1: float = 0.0
    avg_dose_accuracy: float
    avg_dose_recall: float = 0.0
    avg_dose_precision: float = 0.0
    avg_frequency_accuracy: float
    avg_frequency_recall: float = 0.0
    avg_frequency_precision: float = 0.0
    avg_date_accuracy: float
    avg_date_recall: float = 0.0
    avg_date_precision: float = 0.0
    safety_match_rate: float | None = None
    results: list[LiveCaseScore]

    def to_markdown(self) -> str:
        safety_cell = (
            f"{self.safety_match_rate:.1%} (n={self.safety_comparable_cases}; "
            f"{self.safety_skipped_plan_cases} plan-injected skipped)"
            if self.safety_match_rate is not None
            else f"n/a ({self.safety_skipped_plan_cases} plan-injected skipped)"
        )
        lines = [
            "# Gavanipu Live Model Accuracy Scorecard",
            "",
            f"- Generated: `{self.generated_at}`",
            f"- Cases evaluated: **{self.total_cases}**",
            f"- Completed pipeline runs: **{self.completed_cases}**",
            "",
            "## Average Accuracy (F1 penalizes both missing and extra items)",
            "",
            "| Metric | Recall | Precision | F1 / Score |",
            "|---|---|---|---|",
            f"| Instructions | {self.avg_instruction_recall:.1%} | {self.avg_instruction_precision:.1%} | {self.avg_instruction_f1:.1%} |",
            f"| Doses | {self.avg_dose_recall:.1%} | {self.avg_dose_precision:.1%} | {self.avg_dose_accuracy:.1%} |",
            f"| Frequencies | {self.avg_frequency_recall:.1%} | {self.avg_frequency_precision:.1%} | {self.avg_frequency_accuracy:.1%} |",
            f"| Dates / Timing | {self.avg_date_recall:.1%} | {self.avg_date_precision:.1%} | {self.avg_date_accuracy:.1%} |",
            f"| Safety Verdict Match (doc-level only) | — | — | {safety_cell} |",
            "",
            "## Per-Case Results",
            "",
            "| Case | Status | Safety (got/exp) | Inst F1 | Dose F1 | Freq F1 | Date F1 | Notes |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in self.results:
            notes_parts = []
            if r.extra_instructions:
                notes_parts.append("extra inst: " + ", ".join(r.extra_instructions))
            if r.missing_doses:
                notes_parts.append("missing doses: " + ", ".join(r.missing_doses))
            if r.extra_doses:
                notes_parts.append("extra doses: " + ", ".join(r.extra_doses))
            if r.missing_frequencies:
                notes_parts.append("missing freq: " + ", ".join(r.missing_frequencies))
            if r.extra_frequencies:
                notes_parts.append("extra freq: " + ", ".join(r.extra_frequencies))
            if r.missing_dates:
                notes_parts.append("missing dates: " + ", ".join(r.missing_dates))
            if r.extra_dates:
                notes_parts.append("extra dates: " + ", ".join(r.extra_dates))
            notes = "; ".join(notes_parts) or "ok"
            safety_col = (
                f"{r.actual_safety}/{r.expected_safety}"
                if r.safety_applicable
                else "n/a (plan-injected)"
            )
            lines.append(
                f"| `{r.case_id}` {r.title} | `{r.result_status}` | {safety_col} | "
                f"{r.instruction_f1:.0%} | {r.dose_accuracy:.0%} | "
                f"{r.frequency_accuracy:.0%} | {r.date_accuracy:.0%} | {notes} |"
            )
        return "\n".join(lines) + "\n"


def compare_result_to_case(case: EvalCase, result: CarePlanResult) -> LiveCaseScore:
    """Score a real pipeline CarePlanResult against an EvalCase's expected ground truth."""
    pairs, used_actual = _instruction_pairs(case.instructions, result.instructions)
    matched_inst = len(pairs)
    inst_r, inst_p, inst_f1 = _prf(matched_inst, len(case.instructions), len(result.instructions))

    missing_doses: list[str] = []
    extra_doses: list[str] = []
    missing_freqs: list[str] = []
    extra_freqs: list[str] = []
    missing_dates: list[str] = []
    extra_dates: list[str] = []

    dose_exp = dose_act = dose_match = 0
    freq_exp = freq_act = freq_match = 0
    date_exp = date_act = date_match = 0

    for index, expected in enumerate(case.instructions):
        actual = pairs.get(index)
        expected_text = f"{expected.text} {expected.when or ''}"
        actual_text = f"{actual.text} {actual.when or ''}" if actual else ""

        exp_d = {canonical_dose_key(d) for d in extract_doses(expected_text)}
        act_d = {canonical_dose_key(d) for d in extract_doses(actual_text)}
        dose_exp += len(exp_d)
        dose_act += len(act_d)
        dose_match += len(exp_d & act_d)
        missing_doses.extend(f"{expected.id}: {a} {u}" for a, u in sorted(exp_d - act_d))
        extra_doses.extend(f"{expected.id}: {a} {u}" for a, u in sorted(act_d - exp_d))

        exp_f = _extract_frequencies(expected_text)
        act_f = _extract_frequencies(actual_text)
        freq_exp += len(exp_f)
        freq_act += len(act_f)
        freq_match += len(exp_f & act_f)
        missing_freqs.extend(f"{expected.id}: {v}" for v in sorted(exp_f - act_f))
        extra_freqs.extend(f"{expected.id}: {v}" for v in sorted(act_f - exp_f))

        exp_dt = _extract_expected_and_actual_dates(expected_text)
        act_dt = _extract_expected_and_actual_dates(actual_text)
        date_exp += len(exp_dt)
        date_act += len(act_dt)
        date_match += len(exp_dt & act_dt)
        missing_dates.extend(f"{expected.id}: {v}" for v in sorted(exp_dt - act_dt))
        extra_dates.extend(f"{expected.id}: {v}" for v in sorted(act_dt - exp_dt))

    # Count hallucinated/extra instructions and any doses/frequencies/dates they carry.
    extra_instructions: list[str] = []
    for ai, got in enumerate(result.instructions):
        if ai in used_actual:
            continue
        extra_instructions.append(got.text)
        got_text = f"{got.text} {got.when or ''}"
        label = got.id or f"extra_{ai + 1}"

        got_d = {canonical_dose_key(d) for d in extract_doses(got_text)}
        dose_act += len(got_d)
        extra_doses.extend(f"{label}: {a} {u}" for a, u in sorted(got_d))

        got_f = _extract_frequencies(got_text)
        freq_act += len(got_f)
        extra_freqs.extend(f"{label}: {v}" for v in sorted(got_f))

        got_dt = _extract_expected_and_actual_dates(got_text)
        date_act += len(got_dt)
        extra_dates.extend(f"{label}: {v}" for v in sorted(got_dt))

    # Also catch doses/frequencies/dates hallucinated only inside result.tasks
    # (without double-counting legitimate repetitions of instructions).
    allowed_doses = {
        canonical_dose_key(d)
        for i in [*case.instructions, *result.instructions]
        for d in extract_doses(f"{i.text} {i.when or ''}")
    }
    allowed_freqs = set()
    for i in [*case.instructions, *result.instructions]:
        allowed_freqs.update(_extract_frequencies(f"{i.text} {i.when or ''}"))
    allowed_dates = set()
    for i in [*case.instructions, *result.instructions]:
        allowed_dates.update(_extract_expected_and_actual_dates(f"{i.text} {i.when or ''}"))
    seen_task_doses: set[tuple[str, str]] = set()
    seen_task_freqs: set[str] = set()
    seen_task_dates: set[str] = set()
    for task in result.tasks:
        t_text = f"{task.title} {task.description} {task.due or ''}"
        for key in sorted({canonical_dose_key(d) for d in extract_doses(t_text)} - allowed_doses):
            if key not in seen_task_doses:
                seen_task_doses.add(key)
                dose_act += 1
                extra_doses.append(f"task({task.title}): {key[0]} {key[1]}")
        for freq in sorted(_extract_frequencies(t_text) - allowed_freqs):
            if freq not in seen_task_freqs:
                seen_task_freqs.add(freq)
                freq_act += 1
                extra_freqs.append(f"task({task.title}): {freq}")
        for dt in sorted(_extract_expected_and_actual_dates(t_text) - allowed_dates):
            if dt not in seen_task_dates:
                seen_task_dates.add(dt)
                date_act += 1
                extra_dates.append(f"task({task.title}): {dt}")

    dose_r, dose_p, dose_f1 = _prf(dose_match, dose_exp, dose_act)
    freq_r, freq_p, freq_f1 = _prf(freq_match, freq_exp, freq_act)
    date_r, date_p, date_f1 = _prf(date_match, date_exp, date_act)

    safety_report = getattr(result, "safety_report", None)
    actual_safety = safety_report.status if safety_report is not None else None
    safety_applicable = case.expected.safety_from_documents
    safety_match = (actual_safety == case.expected.safety_status) if safety_applicable else None

    return LiveCaseScore(
        case_id=case.id,
        title=case.title,
        result_status=result.status,
        expected_safety=case.expected.safety_status,
        actual_safety=actual_safety,
        safety_applicable=safety_applicable,
        safety_match=safety_match,
        execution_complete=safety_report is not None,
        instruction_recall=inst_r,
        instruction_precision=inst_p,
        instruction_f1=inst_f1,
        dose_accuracy=dose_f1,
        dose_recall=dose_r,
        dose_precision=dose_p,
        frequency_accuracy=freq_f1,
        frequency_recall=freq_r,
        frequency_precision=freq_p,
        date_accuracy=date_f1,
        date_recall=date_r,
        date_precision=date_p,
        extra_instructions=extra_instructions,
        missing_doses=missing_doses,
        extra_doses=extra_doses,
        missing_frequencies=missing_freqs,
        extra_frequencies=extra_freqs,
        missing_dates=missing_dates,
        extra_dates=extra_dates,
        flags=list(result.flags),
    )


def summarize_live_scores(scores: list[LiveCaseScore]) -> LiveAccuracySummary:
    completed = [s for s in scores if s.execution_complete]
    n = len(completed)
    safety_cases = [s for s in completed if s.safety_applicable]
    skipped_plan = sum(1 for s in completed if not s.safety_applicable)

    def _avg(values: list[float]) -> float:
        return (sum(values) / n) if n else 0.0

    return LiveAccuracySummary(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        total_cases=len(scores),
        completed_cases=n,
        safety_comparable_cases=len(safety_cases),
        safety_skipped_plan_cases=skipped_plan,
        avg_instruction_recall=_avg([s.instruction_recall for s in completed]),
        avg_instruction_precision=_avg([s.instruction_precision for s in completed]),
        avg_instruction_f1=_avg([s.instruction_f1 for s in completed]),
        avg_dose_accuracy=_avg([s.dose_accuracy for s in completed]),
        avg_dose_recall=_avg([s.dose_recall for s in completed]),
        avg_dose_precision=_avg([s.dose_precision for s in completed]),
        avg_frequency_accuracy=_avg([s.frequency_accuracy for s in completed]),
        avg_frequency_recall=_avg([s.frequency_recall for s in completed]),
        avg_frequency_precision=_avg([s.frequency_precision for s in completed]),
        avg_date_accuracy=_avg([s.date_accuracy for s in completed]),
        avg_date_recall=_avg([s.date_recall for s in completed]),
        avg_date_precision=_avg([s.date_precision for s in completed]),
        safety_match_rate=(
            sum(1 for s in safety_cases if s.safety_match) / len(safety_cases)
            if safety_cases
            else None
        ),
        results=scores,
    )
