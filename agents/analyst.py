from graph.state import ResearchState
from llm.llama import invoke_llama3
from memory.store import memory_store

def analyst_node(state: ResearchState) -> dict:
    topic = state["topic"]
    
    # Get the latest research data
    latest_research = state["research_data"][-1] if state.get("research_data") else ""
    
    system_prompt = (
        "You are an expert Analyst Agent. Your task is to analyze the provided research "
        "data, identify key themes, draw insights, and structure the information into a "
        "logical outline or set of analytical points. Do NOT draft the final report."
    )
    
    user_prompt = f"Topic: {topic}\n\nResearch Data:\n{latest_research}\n\nProvide your analysis:"
    
    print(f"--- [Analyst] Analyzing data for: {topic} ---")
    analysis_content = invoke_llama3(system_prompt, user_prompt)
    
    # Store analysis in memory
    memory_store.add_memory(state["session_id"], analysis_content, source="analyst")
    
    return {
        "analysis_points": [analysis_content],
        "current_phase": "analysis"
    }
