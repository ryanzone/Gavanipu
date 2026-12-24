"""Placeholders for teammates' work.

Replacements return "passed" or "failed" and add the reasons to `flags`.
"""
from graph.state import AgentState
from workflow.pipeline import safety_node


def verify(state: AgentState) -> dict:
    """Source verification (Shreyash)."""
    return {"verification": "not_run"}


def safety(state: AgentState) -> dict:
    """Priority and safety rules (Syed)."""
    return safety_node(state)
