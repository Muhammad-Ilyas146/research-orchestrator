from graph.state import ResearchState
from llm.llama import invoke_llama3
from memory.store import memory_store

def research_node(state: ResearchState) -> dict:
    topic = state["topic"]
    instructions = state.get("instructions", "")
    iteration = state.get("iteration_count", 0)
    
    # If we have critiques from a previous iteration, use them to guide further research
    critiques_context = ""
    if state.get("critiques"):
        latest_critique = state["critiques"][-1]
        critiques_context = f"\n\nBased on previous review, focus on addressing these critiques:\n{latest_critique}"

    system_prompt = (
        "You are an expert Researcher Agent. Your task is to gather comprehensive "
        "and accurate information about the given topic. Provide structured facts, "
        "data points, and context. Do not write a full report, just raw research."
    )
    
    user_prompt = f"Topic: {topic}\nInstructions: {instructions}{critiques_context}"
    
    print(f"--- [Researcher] Gathering info for: {topic} (Iteration {iteration}) ---")
    research_content = invoke_llama3(system_prompt, user_prompt)
    
    # Store research in memory
    memory_store.add_memory(state["session_id"], research_content, source="researcher")
    
    return {
        "research_data": [research_content],
        "current_phase": "research"
    }
