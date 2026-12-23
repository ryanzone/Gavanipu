"""Placeholders for teammates' work.

Replacements return "passed" or "failed" and add the reasons to `flags`.
"""
from graph.state import AgentState


def verify(state: AgentState) -> dict:
    """Source verification (Shreyash)."""
    return {"verification": "not_run"}


def safety(state: AgentState) -> dict:
    """Priority and safety rules (Syed)."""
    return {"safety": "not_run"}
