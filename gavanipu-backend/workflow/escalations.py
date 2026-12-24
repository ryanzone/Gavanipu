"""Builds structured human/clinician escalation entries from safety findings."""
from workflow.contracts import Escalation, EscalationType, SafetyFinding, Severity

_RULE_TO_ESCALATION: dict[str, tuple[EscalationType, str]] = {
    "SAF-000": (EscalationType.scope_violation, "Hold care plan and inspect the safety engine error."),
    "SAF-001": (EscalationType.scope_violation, "Remove unsupported diagnostic wording; administrative help only."),
    "SAF-002": (EscalationType.scope_violation, "Confirm any medication change with the prescribing clinician or pharmacist."),
    "SAF-003": (EscalationType.contradictory_instruction, "Pause and confirm conflicting instructions with the prescriber."),
    "SAF-004": (EscalationType.unverified_date_or_dose, "Resolve upstream source verification failures before sharing."),
    "SAF-005": (EscalationType.missing_critical_info, "Restore missing critical instructions before patient review."),
    "SAF-006": (EscalationType.unverified_date_or_dose, "Remove invented calendar date and confirm timing from the source note."),
    "SAF-007": (EscalationType.unverified_date_or_dose, "Verify exact medication dose against the source note and pharmacist."),
    "SAF-008": (EscalationType.missing_critical_info, "Complete the plan and source instructions before review."),
    "SAF-009": (EscalationType.missing_critical_info, "Correct ambiguous identifiers before review."),
    "ESC-001": (EscalationType.urgent_clinical_symptom, "Display emergency warning signs prominently for immediate action."),
    "ESC-002": (EscalationType.missing_critical_info, "Confirm patient allergies with the care team."),
    "ESC-003": (EscalationType.missing_critical_info, "Review missing/unextracted test results with the clinician."),
    "ESC-004": (EscalationType.unverified_date_or_dose, "Confirm exact target date with the clinic."),
    "ESC-005": (EscalationType.missing_critical_info, "Obtain missing clinic, dose, or timing details."),
    "ESC-006": (EscalationType.language_limitation, "Provide verified translation or interpreter support."),
    "ESC-007": (EscalationType.missing_critical_info, "Link or verify uncovered instructions and orphan tasks."),
    "ESC-008": (EscalationType.accessibility_mismatch, "Simplify wording to match patient accessibility preferences."),
}


def build_escalations(findings: list[SafetyFinding]) -> list[Escalation]:
    escalations: list[Escalation] = []
    for finding in findings:
        if finding.rule_id in _RULE_TO_ESCALATION:
            esc_type, default_action = _RULE_TO_ESCALATION[finding.rule_id]
            escalations.append(Escalation(
                escalation_type=esc_type,
                severity=finding.severity,
                message=finding.message,
                affected_ids=list(finding.affected_ids),
                recommended_action=finding.recommended_action or default_action,
            ))
    return escalations
