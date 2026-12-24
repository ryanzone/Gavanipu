"""Orchestrates Syed's prioritisation, consistency, safety, and escalation checks."""
from graph.state import AgentState
from schemas.care_plan import Plan
from workflow.appointments import extract_appointments
from workflow.consistency import analyze_consistency
from workflow.contracts import SafetyFinding, SafetyReport, Severity
from workflow.escalations import build_escalations
from workflow.prioritizer import build_timeline_and_recurring, prioritize_plan
from workflow.safety_rules import evaluate_safety_rules


def run_safety(state: AgentState) -> tuple[SafetyReport, Plan | None]:
    """Run all deterministic workflow checks. Fails closed on unexpected errors."""
    try:
        incomplete_findings: list[SafetyFinding] = []
        instruction_ids = [i.id for i in state.instructions]
        document_ids = [d.id for d in state.documents]
        if (
            any(not iid.strip() for iid in instruction_ids + document_ids)
            or len(set(instruction_ids)) != len(instruction_ids)
            or len(set(document_ids)) != len(document_ids)
        ):
            incomplete_findings.append(SafetyFinding(
                rule_id="SAF-009", severity=Severity.blocker, category="ambiguous_ids",
                message="Document and instruction IDs must be nonempty and unique.",
                recommended_action="Correct ambiguous IDs and rerun the workflow.",
            ))
        if state.plan is None or not state.plan.tasks or not state.instructions:
            incomplete_findings.append(SafetyFinding(
                rule_id="SAF-008",
                severity=Severity.blocker,
                category="incomplete_plan",
                message="A care plan with tasks and source instructions is required for safety review.",
                recommended_action="Complete extraction and planning, then rerun the safety review.",
            ))
        consistency = analyze_consistency(state)
        detected_conflict_ids = {
            iid for c in consistency.contradictions for iid in c.get("ids", [])
        }
        updated_plan, enriched_tasks = prioritize_plan(state, extra_conflict_ids=detected_conflict_ids)
        by_id = {i.id: i for i in state.instructions}
        _, recurring_items = build_timeline_and_recurring(enriched_tasks, by_id)
        appointments = extract_appointments(state, has_conflicts=bool(consistency.contradictions))
        findings = incomplete_findings + evaluate_safety_rules(state, consistency, enriched_tasks)
        escalations = build_escalations(findings)

        has_blocker = any(f.severity == Severity.blocker for f in findings)
        status = "failed" if has_blocker else "passed"

        blockers = sum(1 for f in findings if f.severity == Severity.blocker)
        warnings = sum(1 for f in findings if f.severity == Severity.warning)
        summary = f"Safety {status}: {blockers} blocker(s), {warnings} warning(s)."

        report = SafetyReport(
            status=status,
            findings=findings,
            escalations=escalations,
            missing_info=[m["message"] for m in consistency.missing_info],
            contradictions=[c["message"] for c in consistency.contradictions],
            enriched_tasks=enriched_tasks,
            recurring_items=recurring_items,
            appointments=appointments,
            summary=summary,
        )
        return report, updated_plan
    except Exception as exc:
        failure = SafetyFinding(
            rule_id="SAF-000",
            severity=Severity.blocker,
            category="internal_error",
            message=f"Safety engine failed closed: {type(exc).__name__}: {exc}",
            recommended_action="Hold care plan for manual review and inspect the safety engine.",
        )
        report = SafetyReport(
            status="failed",
            findings=[failure],
            escalations=build_escalations([failure]),
            summary=f"Safety failed closed: {type(exc).__name__}",
        )
        return report, state.plan


def safety_node(state: AgentState) -> dict:
    """LangGraph node entry point called by agents/stubs.py:safety(state)."""
    report, updated_plan = run_safety(state)
    new_flags = list(dict.fromkeys(msg for msg in report.flag_messages() if msg not in state.flags))
    update: dict = {
        "safety": report.status,
        "safety_report": report,
        "flags": state.flags + new_flags,
    }
    if updated_plan is not None:
        update["plan"] = updated_plan
    return update
