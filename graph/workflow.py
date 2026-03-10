from langgraph.graph import StateGraph, END
import uuid

from graph.state import ResearchState
from agents.researcher import research_node
from agents.analyst import analyst_node
from agents.writer import writer_node, critic_node, conditional_edge_routing

def build_research_graph():
    # 1. Initialize StateGraph
    workflow = StateGraph(ResearchState)

    # 2. Add Nodes
    workflow.add_node("researcher", research_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("critic", critic_node)

    # 3. Add Edges
    workflow.set_entry_point("researcher")
    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", "writer")
    workflow.add_edge("writer", "critic")

    # 4. Add Conditional Edges based on critic's output
    workflow.add_conditional_edges(
        "critic",
        conditional_edge_routing,
        {
            "approve": END,
            "revise": "researcher" 
        }
    )

    # 5. Compile Graph
    return workflow.compile()

# Global compiled graph
research_graph = build_research_graph()

async def run_research_workflow(topic: str, instructions: str = None) -> dict:
    """Entry point to run the research workflow programmatically."""
    session_id = str(uuid.uuid4())
    
    initial_state = {
        "session_id": session_id,
        "topic": topic,
        "instructions": instructions or "",
        "current_phase": "initialization",
        "iteration_count": 0,
        "research_data": [],
        "analysis_points": [],
        "critiques": [],
        "draft_report": "",
        "final_report": "",
        "is_approved": False
    }

    # Run the compiled graph (invoke is synchronous/blocking, 
    # but we run it in a background task in FastAPI)
    final_state = research_graph.invoke(initial_state)
    
    # Store the final draft as the final report
    final_state["final_report"] = final_state.get("draft_report", "")
    
    return final_state
