"""Deterministic task prioritisation engine.

Replaces the model's guessed priority with transparent, rule-based scoring
and ordering while staying within Ryan's Task.priority Literal values.
"""
from datetime import date, datetime
import re

from graph.state import AgentState
from schemas.care_plan import Instruction, InstructionType, Plan, Task, TimelineItem
from workflow.contracts import DatePrecision, EnrichedTask, PriorityLevel, TaskCategory

_MONTHS = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
EXACT_DATE_RE = re.compile(
    rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})(?:\s+\d{{4}})?|"
    rf"(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|"
    rf"\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}})\b",
    re.IGNORECASE,
)
RELATIVE_DATE_RE = re.compile(
    r"\b(before\s+(?:that|the|your)\s+(?:[a-z][a-z\-]{1,20}\s+){0,2}(?:visit|appointment|follow[\s-]?up)|"
    r"prior\s+to\s+(?:the|your|that)\s+(?:[a-z][a-z\-]{1,20}\s+){0,2}(?:visit|appointment|follow[\s-]?up)|"
    r"after\s+discharge|next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"tomorrow|today|within\s+\d+\s+(?:hour|hours|hr|hrs|day|days|week|weeks)|"
    r"in\s+\d+\s+(?:hour|hours|day|days|week|weeks|month|months)|"
    r"soon|as\s+soon\s+as\s+possible|immediately|right\s+away)\b",
    re.IGNORECASE,
)
# Relative phrases that represent scheduling windows needing human date confirmation
# (excludes emergency immediacy such as "go to ER immediately").
SCHEDULING_RELATIVE_RE = re.compile(
    r"\b(before\s+(?:that|the|your)\s+(?:[a-z][a-z\-]{1,20}\s+){0,2}(?:visit|appointment|follow[\s-]?up)|"
    r"prior\s+to\s+(?:the|your|that)\s+(?:[a-z][a-z\-]{1,20}\s+){0,2}(?:visit|appointment|follow[\s-]?up)|"
    r"after\s+discharge|next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"tomorrow|within\s+\d+\s+(?:hour|hours|hr|hrs|day|days|week|weeks)|"
    r"in\s+\d+\s+(?:hour|hours|day|days|week|weeks|month|months)|"
    r"soon|as\s+soon\s+as\s+possible)\b",
    re.IGNORECASE,
)
WINDOW_RE = re.compile(
    r"\b(daily|twice[\s-]+daily|once[\s-]+daily|three\s+times[\s-]+daily|four\s+times[\s-]+daily|"
    r"once\s+(?:a|per)\s+(?:day|week|month)|twice\s+(?:a|per)\s+(?:day|week|month)|"
    r"three\s+times\s+(?:a|per)\s+(?:day|week)|weekly|monthly|every\s+(?:other\s+)?day|"
    r"every\s+(?:morning|evening|night|week|month)|every\s+\d+\s*(?:hours?|hrs?|days?|weeks?|months?)|"
    r"bid|tid|qid|qd|prn|as\s+needed|with\s+food|at\s+bedtime|morning|evening|most\s+days|ongoing)\b",
    re.IGNORECASE,
)

EMERGENCY_RE = re.compile(
    r"\b(emergency\s+(?:department|room|care)|call\s+(?:911|108|112|999|ambulance)|"
    r"chest\s+pain|trouble\s+breathing|shortness\s+of\s+breath|difficulty\s+breathing|"
    r"confusion|uncontrolled\s+bleeding|severe\s+bleeding|stroke|face\s+drooping|"
    r"slurred\s+speech|anaphylax\w*|throat\s+swelling|loss\s+of\s+consciousness|fainting)\b",
    re.IGNORECASE,
)
HIGH_RISK_MED_RE = re.compile(
    r"\b(warfarin|coumadin|apixaban|rivaroxaban|edoxaban|dabigatran|heparin|enoxaparin|"
    r"anticoagulant|blood\s+thinner|insulin|digoxin|lithium|methotrexate|clopidogrel|amiodarone)\b",
    re.IGNORECASE,
)
PREREQ_RE = re.compile(
    r"\b(before\s+(?:that|the|your)\s+(?:[a-z][a-z\-]{1,20}\s+){0,2}(?:visit|appointment|follow[\s-]?up)|"
    r"prior\s+to\s+(?:the|your|that)\s+(?:[a-z][a-z\-]{1,20}\s+){0,2}(?:visit|appointment|follow[\s-]?up)|"
    r"bring\s+(?:to|results))\b",
    re.IGNORECASE,
)
WITHIN_DAYS_RE = re.compile(r"\bwithin\s+(\d+)\s+(hour|hours|hr|hrs|day|days|week|weeks)\b", re.IGNORECASE)
IN_DAYS_RE = re.compile(r"\bin\s+(\d+)\s+(day|days|week|weeks|month|months)\b", re.IGNORECASE)
IMMEDIATE_RE = re.compile(
    r"\b(immediately|right\s+away|right\s+now|today|same\s+day|urgent(?:ly)?|stat|without\s+delay)\b",
    re.IGNORECASE,
)

_MONTH_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def parse_timeline_date(text: str | None) -> date | None:
    if not text:
        return None
    match = EXACT_DATE_RE.search(text)
    if not match:
        return None
    raw = match.group(0).strip().replace(",", "")
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            pass
    parts = raw.split()
    if len(parts) in (2, 3):
        p0 = re.sub(r"(?<=\d)(?:st|nd|rd|th)$", "", parts[0], flags=re.IGNORECASE)
        p1 = re.sub(r"(?<=\d)(?:st|nd|rd|th)$", "", parts[1], flags=re.IGNORECASE)
        year = int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else 9999
        if p0.isdigit() and p1.lower() in _MONTH_NUM:
            try:
                return date(year, _MONTH_NUM[p1.lower()], int(p0))
            except ValueError:
                return None
        if p0.lower() in _MONTH_NUM and p1.isdigit():
            try:
                return date(year, _MONTH_NUM[p0.lower()], int(p1))
            except ValueError:
                return None
    return None


def classify_date_precision(text: str | None) -> DatePrecision:
    if not text or not text.strip():
        return DatePrecision.unspecified
    if EXACT_DATE_RE.search(text):
        return DatePrecision.exact
    if RELATIVE_DATE_RE.search(text):
        return DatePrecision.relative
    if WINDOW_RE.search(text):
        return DatePrecision.window
    return DatePrecision.unspecified


def _category_for(task: Task, cited: list[Instruction]) -> TaskCategory:
    combined = " ".join([task.title, task.description] + [f"{i.text} {i.quote}" for i in cited])
    types = {i.type for i in cited}
    if InstructionType.warning_sign in types or EMERGENCY_RE.search(combined):
        return TaskCategory.red_flag_watch
    if InstructionType.medication in types:
        return TaskCategory.medication_admin
    if InstructionType.test in types:
        return TaskCategory.labs_or_tests
    if InstructionType.follow_up in types:
        return TaskCategory.appointment
    if InstructionType.diet in types or InstructionType.activity in types:
        return TaskCategory.lifestyle
    if re.search(r"\b(monitor|track|log|record|check\s+(?:blood\s+pressure|sugar|temperature|weight))\b", combined, re.IGNORECASE):
        return TaskCategory.monitoring
    if re.search(r"\b(call|schedule|book|bring|insurance|paperwork|pharmacy|refill)\b", combined, re.IGNORECASE):
        return TaskCategory.administrative
    return TaskCategory.other


def _score_to_level(score: int) -> PriorityLevel:
    if score >= 80:
        return PriorityLevel.critical
    if score >= 60:
        return PriorityLevel.high
    if score >= 35:
        return PriorityLevel.medium
    return PriorityLevel.low


def _timing_adjustment(timing_text: str) -> tuple[int, str | None]:
    if not timing_text:
        return 0, None
    if IMMEDIATE_RE.search(timing_text):
        return 25, "immediate/urgent timing"
    within = WITHIN_DAYS_RE.search(timing_text)
    if within:
        qty = int(within.group(1))
        unit = within.group(2).lower()
        if unit.startswith(("hour", "hr")) or (unit.startswith("day") and qty <= 1):
            return 25, f"due within {qty} {unit}"
        if (unit.startswith("day") and qty <= 7) or (unit.startswith("week") and qty == 1):
            return 10, f"due within {qty} {unit}"
        return 0, f"due within {qty} {unit}"
    ind = IN_DAYS_RE.search(timing_text)
    if ind:
        qty = int(ind.group(1))
        unit = ind.group(2).lower()
        if unit.startswith("day") and qty <= 7:
            return 10, f"due in {qty} {unit}"
        if unit.startswith("month") and qty > 1:
            return -10, f"longer-term ({qty} {unit})"
        return 0, f"due in {qty} {unit}"
    if re.search(r"\btomorrow\b|\bthis\s+week\b|\bnext\s+few\s+days\b", timing_text, re.IGNORECASE):
        return 10, "near-term timing"
    if re.search(r"\b(?:daily|twice[\s-]+daily|once[\s-]+daily|every\s+(?:morning|evening|night|\d+\s+hours?))\b", timing_text, re.IGNORECASE):
        return 5, "recurring daily schedule"
    if re.search(r"\bmost\s+days\b|\bongoing\b|\blong[\s-]?term\b", timing_text, re.IGNORECASE):
        return -10, "routine ongoing habit"
    return 0, None


def prioritize_plan(
    state: AgentState,
    extra_conflict_ids: set[str] | None = None,
) -> tuple[Plan | None, list[EnrichedTask]]:
    """Return a deterministically prioritised copy of state.plan plus metadata."""
    if state.plan is None:
        return None, []

    by_id = {i.id: i for i in state.instructions}
    conflict_ids = {iid for c in state.conflicts for iid in c.instruction_ids}
    if extra_conflict_ids:
        conflict_ids.update(extra_conflict_ids)

    scored: list[tuple[int, int, EnrichedTask]] = []
    for index, task in enumerate(state.plan.tasks):
        cited = [by_id[i] for i in task.instruction_ids if i in by_id]
        category = _category_for(task, cited)
        reasons: list[str] = []
        safety_notes: list[str] = []

        if category == TaskCategory.red_flag_watch:
            score = 95
            reasons.append("emergency/warning-sign instruction")
        elif category == TaskCategory.medication_admin:
            score = 70
            reasons.append("medication administration instruction")
            med_text = " ".join([task.title, task.description] + [f"{i.text} {i.quote}" for i in cited])
            if HIGH_RISK_MED_RE.search(med_text):
                score = 88
                reasons.append("high-risk medication class")
        elif category == TaskCategory.labs_or_tests:
            score = 62
            reasons.append("clinical test/lab instruction")
        elif category == TaskCategory.appointment:
            score = 60
            reasons.append("follow-up appointment")
        elif category == TaskCategory.monitoring:
            score = 50
            reasons.append("symptom/health monitoring")
        elif category == TaskCategory.administrative:
            score = 45
            reasons.append("administrative action")
        elif category == TaskCategory.lifestyle:
            score = 30
            reasons.append("lifestyle/diet/activity guidance")
        else:
            score = 45
            reasons.append("general care task")

        raw_timing = task.due or next((i.when for i in cited if i.when), None)
        # Score timing from explicit due/when fields (not unrelated clauses in full quotes).
        timing_sources = " ".join(filter(None, [raw_timing] + [i.when for i in cited]))
        adj, timing_reason = _timing_adjustment(timing_sources)
        if timing_reason == "recurring daily schedule" and category == TaskCategory.lifestyle:
            adj, timing_reason = 0, None
        if adj:
            score += adj
        if timing_reason:
            reasons.append(timing_reason)

        if category == TaskCategory.labs_or_tests and PREREQ_RE.search(
            " ".join([task.title, task.description] + [f"{i.text} {i.quote}" for i in cited])
        ):
            score = max(score, 74)
            reasons.append("prerequisite before follow-up visit")

        date_precision = classify_date_precision(raw_timing)
        requires_review = False
        escalation_flag = category == TaskCategory.red_flag_watch

        if any(i.id in conflict_ids for i in cited):
            score = max(score, 80)
            requires_review = True
            escalation_flag = True
            reasons.append("linked to conflicting instruction")
            safety_notes.append("Conflicting instruction detected — verify before acting.")

        if any(i.ambiguity for i in cited):
            requires_review = True
            safety_notes.append("Source instruction contains ambiguity.")

        if date_precision == DatePrecision.relative and not EXACT_DATE_RE.search(raw_timing or ""):
            safety_notes.append(f"Relative timing preserved: '{raw_timing}'.")

        score = max(5, min(100, score))
        level = _score_to_level(score)
        updated_task = task.model_copy(update={"priority": level.to_task_priority()})

        enriched = EnrichedTask(
            task=updated_task,
            priority_level=level,
            priority_score=score,
            priority_reason="; ".join(reasons),
            category=category,
            date_precision=date_precision,
            raw_timing_text=raw_timing,
            requires_review=requires_review,
            escalation_flag=escalation_flag,
            safety_notes=safety_notes,
        )
        scored.append((score, index, enriched))

    scored.sort(key=lambda item: (
        item[2].category != TaskCategory.red_flag_watch, -item[0], item[1]
    ))
    enriched_tasks = [item[2] for item in scored]
    sorted_tasks = [e.task for e in enriched_tasks]

    timeline, _ = build_timeline_and_recurring(enriched_tasks, by_id)
    return Plan(tasks=sorted_tasks, timeline=timeline), enriched_tasks


def _is_prerequisite(enriched: EnrichedTask, by_id: dict[str, Instruction]) -> bool:
    cited = [by_id[iid] for iid in enriched.task.instruction_ids if iid in by_id]
    text = " ".join(
        [enriched.task.title, enriched.task.description, enriched.task.due or ""]
        + [f"{i.text} {i.quote} {i.when or ''}" for i in cited]
    )
    return bool(PREREQ_RE.search(text))


def _is_recurring_or_ongoing(enriched: EnrichedTask) -> bool:
    due = enriched.task.due or ""
    if enriched.category == TaskCategory.red_flag_watch:
        return True
    if enriched.date_precision == DatePrecision.exact:
        return False
    if enriched.date_precision == DatePrecision.window:
        if enriched.category == TaskCategory.appointment and not re.search(
            r"\b(?:every|weekly|monthly|daily|ongoing)\b", due, re.IGNORECASE
        ):
            return False
        return True
    if enriched.category == TaskCategory.lifestyle and re.search(
        r"\b(?:from\s+now\s+on|most\s+days|ongoing|long[\s-]?term)\b", due, re.IGNORECASE
    ):
        return True
    return False


_NAMED_VISIT_RE = re.compile(
    r"\b(?:before|prior\s+to)\s+(?:the|your)\s+([a-z][a-z\s-]{2,25}?)\s+(?:visit|appointment|follow[\s-]?up)\b",
    re.IGNORECASE,
)
_GENERIC_VISIT_LABELS = {"next", "upcoming", "scheduled", "first", "second", "other", "same", "routine"}


def match_prerequisite_visit(
    prereq_text: str,
    candidate_visits: list[Instruction],
) -> Instruction | None:
    """Resolve which follow-up visit a prerequisite belongs to without guessing.

    1. If there is exactly one follow-up in the same document, return it.
    2. Otherwise, if the prerequisite names a specific visit/clinic (e.g. "before the
       cardiology visit") and uniquely matches one follow-up's text/quote, return it.
    """
    if len(candidate_visits) == 1:
        return candidate_visits[0]
    named = _NAMED_VISIT_RE.search(prereq_text)
    if named:
        label = named.group(1).strip().casefold()
        if label and label not in _GENERIC_VISIT_LABELS:
            matches = [
                v for v in candidate_visits
                if re.search(rf"\b{re.escape(label)}\b", f"{v.text} {v.quote}", re.IGNORECASE)
            ]
            if len(matches) == 1:
                return matches[0]
    return None


def build_timeline_and_recurring(
    enriched_tasks: list[EnrichedTask],
    by_id: dict[str, Instruction],
) -> tuple[list[TimelineItem], list[TimelineItem]]:
    """Build a sensible chronological timeline and a separate recurring/routine list.

    - Exact-dated items are sorted chronologically.
    - Prerequisite items (e.g. "before that visit") are placed immediately BEFORE the
      matching follow-up visit while keeping their exact original wording.
    - Repeating/ongoing items (daily medicine, walking) and conditional emergency
      guidance live in ``recurring_items`` instead of cluttering the timeline.
    """
    scheduled: list[tuple[int, date, int, EnrichedTask]] = []
    prerequisites: list[EnrichedTask] = []
    recurring: list[TimelineItem] = []

    for pos, enriched in enumerate(enriched_tasks):
        due = enriched.task.due
        if not due:
            continue
        if _is_prerequisite(enriched, by_id) and enriched.date_precision != DatePrecision.exact:
            prerequisites.append(enriched)
            continue
        if _is_recurring_or_ongoing(enriched):
            recurring.append(TimelineItem(when=due, task_title=enriched.task.title))
            continue
        parsed = parse_timeline_date(due)
        if parsed is not None:
            scheduled.append((0, parsed, pos, enriched))
        else:
            scheduled.append((1, date.max, pos, enriched))

    scheduled.sort(key=lambda item: (item[0], item[1], item[2]))

    timeline: list[TimelineItem] = []
    placed: set[int] = set()
    for _, _, _, enriched in scheduled:
        if enriched.category == TaskCategory.appointment:
            visit_ids = set(enriched.task.instruction_ids)
            for index, pre in enumerate(prerequisites):
                if index in placed:
                    continue
                cited_pre = [by_id[i] for i in pre.task.instruction_ids if i in by_id]
                source_docs = {i.source_doc for i in cited_pre}
                same_doc_visits = [
                    i for i in by_id.values()
                    if i.type == InstructionType.follow_up and i.source_doc in source_docs
                ]
                pre_text = " ".join(
                    [pre.task.title, pre.task.description, pre.task.due or ""]
                    + [f"{i.text} {i.quote} {i.when or ''}" for i in cited_pre]
                )
                target = match_prerequisite_visit(pre_text, same_doc_visits)
                if target is not None and target.id in visit_ids:
                    timeline.append(TimelineItem(when=pre.task.due, task_title=pre.task.title))
                    placed.add(index)
        timeline.append(TimelineItem(when=enriched.task.due, task_title=enriched.task.title))

    # Preserve unlinked relative instructions without assigning them to a visit.
    timeline.extend(
        TimelineItem(when=pre.task.due, task_title=pre.task.title)
        for index, pre in enumerate(prerequisites) if index not in placed
    )

    return timeline, recurring
