"""Drafts tasks and a timeline from instructions that passed the quote check."""
import json

from graph.state import AgentState
from llm.client import LLMError
from llm.prompts import PLANNING_SYSTEM
from schemas.care_plan import InstructionType, Plan, TimelineItem

REJECTED = "Task rejected, cites no known instruction: "
UNCOVERED = "No task covers "
UNDATED = "Date needs checking for task "


def run_planning(state: AgentState, client, model: str) -> dict:
    attempts = state.plan_attempts + 1
    user = json.dumps(
        {
            "patient": state.profile.model_dump(),
            "instructions": [i.model_dump(mode="json") for i in state.instructions],
        },
        ensure_ascii=False,
    )
    try:
        draft = client.structured(model, PLANNING_SYSTEM, user, Plan)
    except LLMError as error:
        return {"plan_attempts": attempts, "errors": state.errors + [f"Planning failed: {error}"]}

    by_id = {i.id: i for i in state.instructions}
    tasks, rejected, undated = [], [], []
    for task in draft.tasks:
        if not task.instruction_ids or any(i not in by_id for i in task.instruction_ids):
            rejected.append(task.title)
            continue
        cited = [by_id[i] for i in task.instruction_ids]
        # Only a date or frequency stated by a cited instruction is ever shown.
        stated = list(dict.fromkeys(i.when for i in cited if i.when))
        due = task.due if task.due in stated else stated[0] if len(stated) == 1 else None
        if due is None and (task.due or stated):
            options = ", ".join(stated) or "none stated"
            undated.append(f"{task.title}: model gave {task.due!r}; document says {options}")
        description = task.description
        for item in cited:
            if item.type == InstructionType.medication and item.when:
                if item.when.casefold() not in description.casefold():
                    description = f"{description} ({item.when})"
        tasks.append(task.model_copy(update={"due": due, "description": description}))

    # Code builds the timeline from the tasks; the model only suggests the order.
    order = {item.task_title: n for n, item in enumerate(draft.timeline)}
    dated = sorted((t for t in tasks if t.due), key=lambda t: order.get(t.title, len(order)))
    timeline = [TimelineItem(when=t.due, task_title=t.title) for t in dated]

    covered = {i for t in tasks for i in t.instruction_ids}
    uncovered = [f"{i.id}: {i.text}" for i in state.instructions if i.id not in covered]
    flags = [f for f in state.flags if not f.startswith((REJECTED, UNCOVERED, UNDATED))]
    return {
        "plan": Plan(tasks=tasks, timeline=timeline),
        "plan_attempts": attempts,
        "rejected_tasks": rejected,
        "flags": flags
        + [REJECTED + title for title in rejected]
        + [UNCOVERED + item for item in uncovered]
        + [UNDATED + item for item in undated],
    }
