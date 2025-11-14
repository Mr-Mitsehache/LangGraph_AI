# graph\graph.py
from langgraph.graph import StateGraph, END
from .state import GraphState
from .nodes import router, tool_node, llm_node, llm_final, retrieve_node, rag_llm_node
from .planner.plan_node import plan_node
from .planner.execute_node import execute_node
from .planner.finish_node import finish_node

def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("router", router)
    workflow.add_node("tool", tool_node)
    workflow.add_node("normal", llm_node)
    workflow.add_node("final", llm_final)
    workflow.add_node("retrieve", retrieve_node)  
    workflow.add_node("rag_llm", rag_llm_node)
    workflow.add_node("plan", plan_node)
    workflow.add_node("execute", execute_node)
    workflow.add_node("finish", finish_node)


    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "tool": "tool",
            "normal": "normal",
            "rag": "retrieve",
            "plan": "plan",
        }
    )

    workflow.add_edge("tool", "final")
    workflow.add_edge("normal", "final")

    # rag flow: retrieve → rag_llm → END
    workflow.add_edge("retrieve", "rag_llm")
    workflow.add_edge("rag_llm", END)

    workflow.add_edge("final", END)

    # หลังจาก plan → execute
    workflow.add_edge("plan", "execute")

    # loop execute → execute → finish
    workflow.add_conditional_edges(
        "execute",
        lambda state: "continue" if state["current_step"] + 1 < len(state["plan"]) else "finish",
        {
            "continue": "execute",
            "finish": "finish",
        }
    )

    return workflow.compile()
