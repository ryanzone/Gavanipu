from enum import Enum
from typing import Literal

from pydantic import BaseModel


class InstructionType(str, Enum):
    medication = "medication"
    follow_up = "follow_up"
    test = "test"
    diet = "diet"
    activity = "activity"
    warning_sign = "warning_sign"
    other = "other"


class Instruction(BaseModel):
    id: str = ""
    type: InstructionType
    text: str
    when: str | None
    source_doc: str
    quote: str
    ambiguity: str | None


class Conflict(BaseModel):
    instruction_ids: list[str]
    description: str


class Extraction(BaseModel):
    instructions: list[Instruction]
    conflicts: list[Conflict]


class Task(BaseModel):
    title: str
    description: str
    due: str | None
    priority: Literal["high", "medium", "low"]
    instruction_ids: list[str]


class TimelineItem(BaseModel):
    when: str
    task_title: str


class Plan(BaseModel):
    tasks: list[Task]
    timeline: list[TimelineItem]


class CarePlanResult(BaseModel):
    status: Literal["verified", "unverified", "needs_review"]
    instructions: list[Instruction]
    tasks: list[Task]
    timeline: list[TimelineItem]
    flags: list[str]
    trace: list[str]
