"""Safety rules enforcing Gavanipu's administrative-only and clinical guardrails."""
import re

from graph.state import AgentState
from schemas.care_plan import InstructionType
from workflow.consistency import ConsistencyFindings, _extract_doses
from workflow.contracts import EnrichedTask, SafetyFinding, Severity

DIAGNOSIS_ASSERTION_RE = re.compile(
    r"\b(you\s+(?:have|likely\s+have|probably\s+have|are\s+diagnosed\s+with)|"
    r"diagnosed\s+with|diagnosis\s+is|confirms?\s+(?:a\s+diagnosis\s+of|that\s+you\s+have)|"
    r"appears?\s+to\s+be\s+(?:diabetes|hypertension|heart\s+failure|infection|pneumonia|stroke|anemia|asthma|cancer))\b",
    re.IGNORECASE,
)
MED_CHANGE_RE = re.compile(
    r"\b(?P<verb>increase|decrease|double|halve|titrate|switch|substitute|change\s+(?:your|the)\s+dose|"
    r"stop\s+taking|discontinue|start\s+taking|begin\s+taking|add\s+a\s+(?:new\s+)?medication)\b",
    re.IGNORECASE,
)
CRITICAL_TYPES = {InstructionType.warning_sign, InstructionType.medication}


def evaluate_safety_rules(
    state: AgentState,
    consistency: ConsistencyFindings,
    enriched_tasks: list[EnrichedTask],
) -> list[SafetyFinding]:
    """Run all deterministic blocker and warning rules against state and plan."""
    findings: list[SafetyFinding] = []
    by_id = {i.id: i for i in state.instructions}
    docs_by_id = {d.id: d.text for d in state.documents}
    tasks = state.plan.tasks if state.plan else []

    # SAF-004: Upstream verification failure from Shreyash.
    if state.verification == "failed":
        findings.append(SafetyFinding(
            rule_id="SAF-004",
            severity=Severity.blocker,
            category="verification_failed",
            message="Upstream source verification failed; care plan cannot be marked safe.",
            recommended_action="Resolve upstream verification issues before sharing the care plan.",
        ))

    # SAF-001: No new diagnosis not quoted in source.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        source_blob = " ".join(
            [i.text for i in cited]
            + [i.quote for i in cited]
            + [docs_by_id.get(i.source_doc, "") for i in cited]
        ).casefold()
        for match in DIAGNOSIS_ASSERTION_RE.finditer(f"{task.title} {task.description}"):
            phrase = match.group(0)
            if phrase.casefold() not in source_blob:
                findings.append(SafetyFinding(
                    rule_id="SAF-001",
                    severity=Severity.blocker,
                    category="scope_violation",
                    message=f"Task '{task.title}' contains diagnostic language not present in the source document: '{phrase}'.",
                    affected_ids=list(task.instruction_ids),
                    evidence=phrase,
                    recommended_action="Remove diagnostic wording and quote only administrative instructions from the source.",
                ))

    # SAF-002: No prescribing or medication changes unsupported by source.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        source_blob = " ".join([f"{i.text} {i.quote}" for i in cited]).casefold()
        for match in MED_CHANGE_RE.finditer(f"{task.title} {task.description}"):
            verb = match.group("verb")
            phrase = " ".join(verb.split()).casefold()
            if phrase not in source_blob:
                findings.append(SafetyFinding(
                    rule_id="SAF-002",
                    severity=Severity.blocker,
                    category="scope_violation",
                    message=f"Task '{task.title}' suggests a medication change ('{verb}') not supported by the cited instruction.",
                    affected_ids=list(task.instruction_ids),
                    evidence=verb,
                    recommended_action="Confirm any medication change directly with the prescribing clinician or pharmacist.",
                ))

    # SAF-003: Unresolved contradictions.
    for conflict in consistency.contradictions:
        findings.append(SafetyFinding(
            rule_id="SAF-003",
            severity=Severity.blocker,
            category="contradiction",
            message=conflict["message"],
            affected_ids=conflict.get("ids", []),
            evidence=conflict.get("evidence"),
            recommended_action="Flag for clinician review to resolve the conflicting instructions before acting.",
        ))

    # SAF-005: Silently dropped critical instruction (warning_sign or medication).
    for inst in consistency.uncovered_instructions:
        if inst.type in CRITICAL_TYPES:
            findings.append(SafetyFinding(
                rule_id="SAF-005",
                severity=Severity.blocker,
                category="coverage_gap",
                message=f"Critical {inst.type.value} instruction {inst.id} is not covered by any task: {inst.text}",
                affected_ids=[inst.id],
                evidence=inst.quote,
                recommended_action="Add a task covering this instruction or flag the plan for human review.",
            ))
        else:
            findings.append(SafetyFinding(
                rule_id="ESC-007",
                severity=Severity.warning,
                category="coverage_gap",
                message=f"Instruction {inst.id} ({inst.type.value}) is not covered by any task: {inst.text}",
                affected_ids=[inst.id],
                evidence=inst.quote,
                recommended_action="Review whether this instruction should be added to the care plan.",
            ))

    # SAF-006: Hallucinated / unsupported absolute calendar date.
    for item in consistency.unsupported_dates:
        findings.append(SafetyFinding(
            rule_id="SAF-006",
            severity=Severity.blocker,
            category="date_fidelity",
            message=item["message"],
            affected_ids=item.get("ids", []),
            evidence=", ".join(item.get("invented_dates", [])),
            recommended_action="Remove the unsupported date and preserve the exact timing text from the document.",
        ))

    # SAF-007: Dose/unit mismatch between task and cited source instruction/quote.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        if not cited:
            continue
        source_doses = _extract_doses(" ".join(f"{i.text} {i.quote}" for i in cited))
        task_doses = _extract_doses(f"{task.title} {task.description}")
        if task_doses and task_doses - source_doses:
            extra = ", ".join(f"{a} {u}" for a, u in sorted(task_doses - source_doses))
            expected = ", ".join(f"{a} {u}" for a, u in sorted(source_doses)) or "none stated"
            findings.append(SafetyFinding(
                rule_id="SAF-007",
                severity=Severity.blocker,
                category="dose_mismatch",
                message=f"Task '{task.title}' states dose '{extra}' not matching cited source ({expected}).",
                affected_ids=list(task.instruction_ids),
                evidence=extra,
                recommended_action="Verify exact medication dose against the source document and prescribing clinician.",
            ))

    # ESC-001: Red-flag warning signs present — keep visible as an escalation note (info if already covered at high priority).
    for inst in state.instructions:
        if inst.type == InstructionType.warning_sign:
            covering = [e for e in enriched_tasks if inst.id in e.task.instruction_ids]
            if covering and all(e.task.priority == "high" for e in covering):
                findings.append(SafetyFinding(
                    rule_id="ESC-001",
                    severity=Severity.info,
                    category="red_flag_watch",
                    message=f"Red-flag warning sign {inst.id} is covered and ranked high priority.",
                    affected_ids=[inst.id],
                    evidence=inst.quote,
                    recommended_action="Display prominently so the patient knows when to seek emergency care.",
                ))

    # ESC-002, ESC-003, ESC-005: Missing critical info.
    for item in consistency.missing_info:
        findings.append(SafetyFinding(
            rule_id=item["code"],
            severity=Severity.warning,
            category="missing_info",
            message=item["message"],
            affected_ids=item.get("ids", []),
            recommended_action="Confirm missing information with the patient or healthcare provider.",
        ))

    # ESC-004: Relative/ambiguous timing requiring human confirmation.
    for item in consistency.relative_dates:
        findings.append(SafetyFinding(
            rule_id="ESC-004",
            severity=Severity.warning,
            category="relative_timing",
            message=item["message"],
            affected_ids=item.get("ids", []),
            evidence=item.get("raw_timing"),
            recommended_action="Confirm the exact target date with the clinic or care team.",
        ))

    # ESC-006: Non-English patient language request.
    if consistency.language_limitation:
        findings.append(SafetyFinding(
            rule_id="ESC-006",
            severity=Severity.warning,
            category="language_limitation",
            message=consistency.language_limitation,
            recommended_action="Provide a verified translation or interpreter support before patient use.",
        ))

    # ESC-007: Orphan tasks citing unknown or empty instruction IDs.
    for task in consistency.orphan_tasks:
        findings.append(SafetyFinding(
            rule_id="ESC-007",
            severity=Severity.warning,
            category="orphan_task",
            message=f"Task '{task.title}' cites no valid source instruction.",
            affected_ids=list(task.instruction_ids),
            recommended_action="Link the task to a verified source instruction or remove it.",
        ))

    # ESC-008: Simple-words accessibility mismatch.
    for item in consistency.accessibility_issues:
        findings.append(SafetyFinding(
            rule_id="ESC-008",
            severity=Severity.warning,
            category="accessibility_mismatch",
            message=item["message"],
            affected_ids=item.get("ids", []),
            recommended_action="Rewrite task instructions in shorter, plain-language sentences.",
        ))

    return findings
