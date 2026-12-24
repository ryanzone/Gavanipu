from workflow.contracts import (
    DatePrecision,
    EscalationType,
    PriorityLevel,
    SafetyFinding,
    SafetyReport,
    Severity,
)


def test_priority_level_maps_to_ryan_task_priority():
    assert PriorityLevel.critical.to_task_priority() == "high"
    assert PriorityLevel.high.to_task_priority() == "high"
    assert PriorityLevel.medium.to_task_priority() == "medium"
    assert PriorityLevel.low.to_task_priority() == "low"


def test_safety_finding_format_flag():
    finding = SafetyFinding(
        rule_id="SAF-002",
        severity=Severity.blocker,
        category="scope_violation",
        message="Unauthorized medication change.",
        affected_ids=["i1", "i2"],
    )
    assert finding.format_flag() == "[SAFETY:BLOCKER][SAF-002] Unauthorized medication change. (i1, i2)"


def test_safety_report_excludes_info_flags_by_default():
    report = SafetyReport(
        status="passed",
        findings=[
            SafetyFinding(rule_id="ESC-001", severity=Severity.info, category="red_flag_watch", message="Covered."),
            SafetyFinding(rule_id="ESC-002", severity=Severity.warning, category="missing_info", message="Missing allergies."),
        ],
    )
    assert report.flag_messages() == ["[SAFETY:WARNING][ESC-002] Missing allergies."]
    assert len(report.flag_messages(include_info=True)) == 2
    assert DatePrecision.relative.value == "relative"
    assert EscalationType.urgent_clinical_symptom.value == "urgent_clinical_symptom"
