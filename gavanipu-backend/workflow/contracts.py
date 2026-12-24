"""Structured schemas for task prioritisation, safety checks, and escalations.

Kept separate from schemas/care_plan.py so Ryan's Task.priority Literal
("high" | "medium" | "low") and Janavi's CarePlanResult contract stay intact.
"""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from schemas.care_plan import CarePlanResult, Task, TimelineItem


class PriorityLevel(str, Enum):
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"

    def to_task_priority(self) -> Literal["high", "medium", "low"]:
        if self in (PriorityLevel.critical, PriorityLevel.high):
            return "high"
        if self == PriorityLevel.medium:
            return "medium"
        return "low"


class Severity(str, Enum):
    info = "info"
    warning = "warning"
    blocker = "blocker"


class TaskCategory(str, Enum):
    red_flag_watch = "red_flag_watch"
    medication_admin = "medication_admin"
    appointment = "appointment"
    labs_or_tests = "labs_or_tests"
    monitoring = "monitoring"
    lifestyle = "lifestyle"
    administrative = "administrative"
    other = "other"


class DatePrecision(str, Enum):
    exact = "exact"
    relative = "relative"
    window = "window"
    unspecified = "unspecified"


class EscalationType(str, Enum):
    urgent_clinical_symptom = "urgent_clinical_symptom"
    contradictory_instruction = "contradictory_instruction"
    missing_critical_info = "missing_critical_info"
    scope_violation = "scope_violation"
    unverified_date_or_dose = "unverified_date_or_dose"
    language_limitation = "language_limitation"
    accessibility_mismatch = "accessibility_mismatch"


class SafetyFinding(BaseModel):
    rule_id: str
    severity: Severity
    category: str
    message: str
    affected_ids: list[str] = Field(default_factory=list)
    evidence: str | None = None
    recommended_action: str | None = None

    def format_flag(self) -> str:
        label = self.severity.value.upper()
        suffix = f" ({', '.join(self.affected_ids)})" if self.affected_ids else ""
        return f"[SAFETY:{label}][{self.rule_id}] {self.message}{suffix}"


class Escalation(BaseModel):
    escalation_type: EscalationType
    severity: Severity
    message: str
    affected_ids: list[str] = Field(default_factory=list)
    recommended_action: str


class EnrichedTask(BaseModel):
    task: Task
    priority_level: PriorityLevel
    priority_score: int = Field(ge=0, le=100)
    priority_reason: str
    category: TaskCategory
    date_precision: DatePrecision
    raw_timing_text: str | None = None
    requires_review: bool = False
    escalation_flag: bool = False
    safety_notes: list[str] = Field(default_factory=list)


class AppointmentItem(BaseModel):
    id: str
    kind: Literal["appointment", "test"]
    title: str
    when: str | None = None
    date_precision: DatePrecision = DatePrecision.unspecified
    source_doc: str | None = None
    instruction_ids: list[str] = Field(default_factory=list)
    to_bring_or_do: list[str] = Field(default_factory=list)
    questions_for_clinician: list[str] = Field(default_factory=list)


class SafetyReport(BaseModel):
    status: Literal["passed", "failed"]
    findings: list[SafetyFinding] = Field(default_factory=list)
    escalations: list[Escalation] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    enriched_tasks: list[EnrichedTask] = Field(default_factory=list)
    recurring_items: list[TimelineItem] = Field(default_factory=list)
    appointments: list[AppointmentItem] = Field(default_factory=list)
    summary: str = ""

    def flag_messages(self, include_info: bool = False) -> list[str]:
        levels = {Severity.warning, Severity.blocker}
        if include_info:
            levels.add(Severity.info)
        return [f.format_flag() for f in self.findings if f.severity in levels]


class WorkflowCarePlanResult(CarePlanResult):
    """The existing result with structured workflow findings for review."""

    safety_report: SafetyReport | None = None
    appointments: list[AppointmentItem] = Field(default_factory=list)
    recurring_items: list[TimelineItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_workflow_views(self) -> "WorkflowCarePlanResult":
        if self.safety_report is not None:
            if not self.appointments and self.safety_report.appointments:
                self.appointments = list(self.safety_report.appointments)
            if not self.recurring_items and self.safety_report.recurring_items:
                self.recurring_items = list(self.safety_report.recurring_items)
        return self
