"""The only channel agents use to communicate."""
from pydantic import BaseModel

from schemas.care_plan import Conflict, Instruction, Plan
from schemas.patient import Document, PatientProfile
from workflow.contracts import SafetyReport


class AgentState(BaseModel):
    profile: PatientProfile
    documents: list[Document]
    instructions: list[Instruction] = []
    rejected: list[Instruction] = []
    conflicts: list[Conflict] = []
    extracted: bool = False
    plan: Plan | None = None
    rejected_tasks: list[str] = []
    verification: str | None = None
    safety: str | None = None
    safety_report: SafetyReport | None = None
    flags: list[str] = []
    errors: list[str] = []
    extract_attempts: int = 0
    plan_attempts: int = 0
    turns: int = 0
    next_move: str = ""
    trace: list[str] = []
