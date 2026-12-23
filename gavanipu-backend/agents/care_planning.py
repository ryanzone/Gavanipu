"""Drafts tasks and a timeline from instructions that passed the quote check."""
import json

from graph.state import AgentState
from llm.client import LLMError
from llm.prompts import PLANNING_SYSTEM
from schemas.care_plan import Plan

REJECTED = "Task rejected, cites no known instruction: "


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

    dates = {i.id: i.when for i in state.instructions}
    tasks, rejected = [], []
    for task in draft.tasks:
        if not task.instruction_ids or any(i not in dates for i in task.instruction_ids):
            rejected.append(task.title)
            continue
        # A date the cited instructions do not state is never shown.
        if task.due not in {dates[i] for i in task.instruction_ids}:
            task = task.model_copy(update={"due": None})
        tasks.append(task)

    titles = {t.title for t in tasks}
    stated = {when for when in dates.values() if when}
    timeline = [i for i in draft.timeline if i.task_title in titles and i.when in stated]

    flags = [f for f in state.flags if not f.startswith(REJECTED)]
    return {
        "plan": Plan(tasks=tasks, timeline=timeline),
        "plan_attempts": attempts,
        "rejected_tasks": rejected,
        "flags": flags + [REJECTED + title for title in rejected],
    }
