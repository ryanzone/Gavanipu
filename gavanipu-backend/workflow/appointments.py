"""Extracts structured appointments, tests, prerequisites, and clinician questions.

Strictly administrative:
- `to_bring_or_do` only includes items explicitly stated in the source documents.
- `questions_for_clinician` only ask neutral questions; they never advise,
  diagnose, or recommend medication changes.
"""
import re

from graph.state import AgentState
from schemas.care_plan import Instruction, InstructionType
from workflow.consistency import (
    ALLERGY_LINE_RE,
    NO_VALUE_RE,
    RESULT_LINE_RE,
    extract_header_values,
)
from workflow.contracts import AppointmentItem, DatePrecision
from workflow.prioritizer import PREREQ_RE, classify_date_precision, match_prerequisite_visit

_BRING_RE = re.compile(r"\bbring\s+([^.;\n]+)", re.IGNORECASE)
_NEG_BRING_RE = re.compile(r"\b(?:do\s+not|don't|never|no\s+need\s+to|avoid)\s+$", re.IGNORECASE)


def _extract_source_facts(state: AgentState) -> tuple[list[str], list[str]]:
    all_text = "\n".join(d.text for d in state.documents)
    allergies = [
        value for value in extract_header_values(all_text, ALLERGY_LINE_RE)
        if not NO_VALUE_RE.match(value)
    ]
    results = [
        value for value in extract_header_values(all_text, RESULT_LINE_RE)
        if not NO_VALUE_RE.match(value)
    ]
    return allergies, results


def _bring_items_from(inst: Instruction) -> list[str]:
    items: list[str] = []
    for match in _BRING_RE.finditer(inst.quote):
        prefix = inst.quote[max(0, match.start() - 25):match.start()]
        if _NEG_BRING_RE.search(prefix):
            continue
        phrase = match.group(0).strip().rstrip(".")
        if phrase and phrase not in items:
            items.append(phrase)
    return items


def _questions_for_appointment(
    inst: Instruction,
    state: AgentState,
    allergies: list[str],
    results: list[str],
    has_prereq: bool,
    has_conflicts: bool,
) -> list[str]:
    questions: list[str] = []
    precision = classify_date_precision(inst.when)

    if inst.ambiguity:
        questions.append(f"Could you clarify this instruction: {inst.ambiguity}?")
    if precision in (DatePrecision.relative, DatePrecision.unspecified):
        questions.append(f"Could you confirm the exact date and time for '{inst.text}'?")
    if has_prereq:
        questions.append("Could you confirm when and where I should complete the required test before this visit?")
    for allergy in allergies:
        questions.append(f"Should we review my recorded allergy ({allergy}) in relation to my current medications?")
    for result in results:
        questions.append(f"Could you explain what my recorded result ({result}) means for my follow-up plan?")
    if has_conflicts or state.conflicts:
        questions.append("There are conflicting instructions in my notes — could you confirm which ones I should follow?")

    return list(dict.fromkeys(questions))


def _questions_for_test(inst: Instruction) -> list[str]:
    questions: list[str] = []
    precision = classify_date_precision(inst.when)
    if inst.ambiguity:
        questions.append(f"Could you clarify this test instruction: {inst.ambiguity}?")
    if precision in (DatePrecision.relative, DatePrecision.unspecified):
        questions.append(f"Could you confirm the exact date to complete '{inst.text}'?")
    if re.search(r"\bfasting\b", f"{inst.text} {inst.quote}", re.IGNORECASE):
        questions.append("Could you confirm how many hours I should fast and whether to take regular medicines beforehand?")
    return list(dict.fromkeys(questions))


def extract_appointments(state: AgentState, has_conflicts: bool = False) -> list[AppointmentItem]:
    """Build structured appointments and tests from `follow_up` and `test` instructions."""
    follow_ups = [i for i in state.instructions if i.type == InstructionType.follow_up]
    tests = [i for i in state.instructions if i.type == InstructionType.test]
    if not follow_ups and not tests:
        return []

    allergies, results = _extract_source_facts(state)
    prereq_tests = [
        t for t in tests if PREREQ_RE.search(f"{t.text} {t.quote} {t.when or ''}")
    ]

    appointments: list[AppointmentItem] = []

    for idx, inst in enumerate(follow_ups, start=1):
        to_bring_or_do = _bring_items_from(inst)
        linked_ids = [inst.id] if inst.id else []

        # Link prerequisite tests only when the document explicitly says "before that visit" / etc.
        has_prereq = False
        for test in prereq_tests:
            # Resolve by unique follow-up in the same doc, or by an explicit clinic name
            # like "before the cardiology visit". Never guess when ambiguous.
            same_doc = [f for f in follow_ups if f.source_doc == test.source_doc]
            target = match_prerequisite_visit(f"{test.text} {test.quote} {test.when or ''}", same_doc)
            if target is None or target.id != inst.id:
                continue
            has_prereq = True
            label = f"{test.text} ({test.when})" if test.when else test.text
            if label not in to_bring_or_do:
                to_bring_or_do.append(label)
            if test.id and test.id not in linked_ids:
                linked_ids.append(test.id)

        appointments.append(AppointmentItem(
            id=f"appt_{idx}",
            kind="appointment",
            title=inst.text,
            when=inst.when,
            date_precision=classify_date_precision(inst.when),
            source_doc=inst.source_doc,
            instruction_ids=linked_ids,
            to_bring_or_do=to_bring_or_do,
            questions_for_clinician=_questions_for_appointment(
                inst, state, allergies, results, has_prereq, has_conflicts
            ),
        ))

    for idx, inst in enumerate(tests, start=1):
        appointments.append(AppointmentItem(
            id=f"test_{idx}",
            kind="test",
            title=inst.text,
            when=inst.when,
            date_precision=classify_date_precision(inst.when),
            source_doc=inst.source_doc,
            instruction_ids=[inst.id] if inst.id else [],
            to_bring_or_do=_bring_items_from(inst),
            questions_for_clinician=_questions_for_test(inst),
        ))

    return appointments
