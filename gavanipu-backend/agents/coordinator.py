"""Code decides which moves are legal; the model picks only when there is a choice."""
import json
from typing import Literal

from pydantic import create_model

from graph.state import AgentState
from llm.client import LLMError
from llm.prompts import COORDINATOR_SYSTEM

MAX_TURNS = 10
STOP = "stop_for_review"


def legal_moves(state: AgentState) -> list[str]:
    if not state.extracted:
        if state.extract_attempts == 0:
            return ["extract"]
        return ["extract", STOP] if state.extract_attempts == 1 else [STOP]
    if not state.instructions:
        return [STOP]
    if state.plan is None:
        if state.plan_attempts < 2:
            return ["plan", STOP]
        return [STOP]
    if state.verification is None:
        if state.rejected_tasks and state.plan_attempts < 2:
            return ["plan", "verify"]
        return ["verify"]
    return ["safety"] if state.safety is None else ["finish"]


def coordinate(state: AgentState, client, model: str) -> dict:
    turns = state.turns + 1
    update = {"turns": turns}
    moves = legal_moves(state)

    if state.turns >= MAX_TURNS:
        move, reason = STOP, "turn limit reached"
        update["flags"] = state.flags + [f"Stopped after {MAX_TURNS} coordinator turns."]
    elif len(moves) == 1:
        move, reason = moves[0], "only legal move"
    else:
        move, reason = _ask(state, moves, client, model)

    update["next_move"] = move
    update["trace"] = state.trace + [f"{turns}. {move}: {reason}"]
    return update


def _ask(state: AgentState, moves: list[str], client, model: str) -> tuple[str, str]:
    reply_schema = create_model("Choice", choice=(Literal[tuple(moves)], ...), reason=(str, ...))
    # Numbers only: flags and errors can carry document text.
    summary = {
        "allowed": moves,
        "instructions": len(state.instructions),
        "rejected_instructions": len(state.rejected),
        "rejected_tasks": len(state.rejected_tasks),
        "extract_attempts": state.extract_attempts,
        "plan_attempts": state.plan_attempts,
        "flags": len(state.flags),
        "errors": len(state.errors),
    }
    try:
        reply = client.structured(model, COORDINATOR_SYSTEM, json.dumps(summary), reply_schema)
    except (LLMError, ValueError) as error:
        fallback = STOP if STOP in moves else "verify" if "verify" in moves else moves[0]
        return fallback, f"model choice unusable ({type(error).__name__})"
    return reply.choice, reply.reason
