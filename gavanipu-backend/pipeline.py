"""Entry point for the API: documents and a profile in, care plan out."""
from graph.build import build_graph
from graph.state import AgentState
from llm.client import LLMClient
from llm.config import Settings, load_settings
from schemas.patient import Document, PatientProfile
from workflow.contracts import WorkflowCarePlanResult


def run_pipeline(
    documents: list[Document],
    profile: PatientProfile,
    client=None,
    settings: Settings | None = None,
) -> WorkflowCarePlanResult:
    ids = [d.id for d in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("Document ids must be unique.")

    settings = settings or load_settings()
    client = client or LLMClient(settings)
    start = AgentState(profile=profile, documents=documents)
    state = AgentState.model_validate(build_graph(client, settings).invoke(start))

    return WorkflowCarePlanResult(
        status=_status(state),
        instructions=state.instructions,
        tasks=state.plan.tasks if state.plan else [],
        timeline=state.plan.timeline if state.plan else [],
        flags=state.flags + state.errors + [f"Not in the document: {i.text}" for i in state.rejected],
        trace=state.trace,
        safety_report=state.safety_report,
    )


def _status(state: AgentState) -> str:
    checks = (state.verification, state.safety)
    failed = any(c not in (None, "passed", "not_run") for c in checks)
    if (
        state.next_move != "finish" or state.flags or state.errors or state.rejected
        or state.rejected_tasks or not state.instructions or not state.plan
        or not state.plan.tasks or failed
    ):
        return "needs_review"
    return "verified" if checks == ("passed", "passed") else "unverified"
