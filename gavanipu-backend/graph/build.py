"""The LangGraph graph: every agent hands control back to the coordinator."""
from functools import partial

from langgraph.graph import END, START, StateGraph

from agents.care_planning import run_planning
from agents.coordinator import coordinate
from agents.document_intelligence import run_extraction
from agents.stubs import safety, verify
from graph.state import AgentState
from llm.config import Settings


def build_graph(client, settings: Settings):
    # Node names must differ from state field names.
    agents = {
        "extract": ("document_agent", partial(run_extraction, client=client, model=settings.document_model)),
        "plan": ("planning_agent", partial(run_planning, client=client, model=settings.care_model)),
        "verify": ("verification_agent", verify),
        "safety": ("safety_agent", safety),
    }
    graph = StateGraph(AgentState)
    graph.add_node("coordinator", partial(coordinate, client=client, model=settings.coordinator_model))
    for node, agent in agents.values():
        graph.add_node(node, agent)
        graph.add_edge(node, "coordinator")

    routes = {move: node for move, (node, _) in agents.items()}
    routes.update({"finish": END, "stop_for_review": END})
    graph.add_edge(START, "coordinator")
    graph.add_conditional_edges("coordinator", lambda state: state.next_move, routes)
    return graph.compile()
