from graph.state import ResearchState
from llm.llama import invoke_llama3
from memory.store import memory_store
import json

def writer_node(state: ResearchState) -> dict:
    topic = state["topic"]
    
    # Gather context
    research_context = "\n\n".join(state.get("research_data", []))
    analysis_context = "\n\n".join(state.get("analysis_points", []))
    
    system_prompt = (
        "You are an expert Writer Agent. Your task is to write a comprehensive, "
        "well-structured, and engaging report based on the provided research and analysis. "
        "Format the output entirely in Markdown."
    )
    
    user_prompt = (
        f"Topic: {topic}\n\n"
        f"Research Data:\n{research_context}\n\n"
        f"Analysis Points:\n{analysis_context}\n\n"
        "Draft the full report:"
    )
    
    print(f"--- [Writer] Drafting report for: {topic} ---")
    draft_content = invoke_llama3(system_prompt, user_prompt)
    
    # Store draft in memory
    memory_store.add_memory(state["session_id"], draft_content, source="writer")
    
    return {
        "draft_report": draft_content,
        "current_phase": "drafting"
    }

def critic_node(state: ResearchState) -> dict:
    topic = state["topic"]
    draft = state.get("draft_report", "")
    iteration = state.get("iteration_count", 0)
    
    system_prompt = (
        "You are a strict Critic Agent. Review the provided draft report. Evaluate it for "
        "accuracy, depth, flow, and completeness against standard professional expectations. "
        "You MUST output ONLY a valid JSON object with exactly two keys: "
        "'is_approved' (boolean) and 'feedback' (string detailing necessary improvements or approval reason). "
        "If you approve, 'is_approved' must be true. If it needs work, it must be false."
    )
    
    user_prompt = f"Topic: {topic}\n\nDraft Report:\n{draft}\n\nProvide your JSON review:"
    
    print(f"--- [Critic] Reviewing draft (Iteration {iteration}) ---")
    try:
        review_response = invoke_llama3(system_prompt, user_prompt)
        
        # Clean up in case the LLM returned markdown blocks like ```json ... ```
        clean_json = review_response.strip().replace('```json', '').replace('```', '')
        review = json.loads(clean_json)
        
        is_approved = review.get("is_approved", False)
        feedback = review.get("feedback", "No feedback provided by critic.")
    except Exception as e:
        print(f"Critic JSON parsing failed: {e}. Defaulting to not approved.")
        is_approved = False
        feedback = f"Critic failed to provide valid feedback. Raw output: {review_response}"
        
    # Auto-approve after 3 iterations to prevent infinite loops
    if iteration >= 2 and not is_approved:
        print("--- [Critic] Auto-approving due to max iterations reached ---")
        is_approved = True
        feedback += " (Auto-approved due to reaching iteration limit)"

    # Store critique in memory
    memory_store.add_memory(state["session_id"], feedback, source="critic")

    return {
        "critiques": [feedback],
        "is_approved": is_approved,
        "iteration_count": state.get("iteration_count", 0) + 1,
        "current_phase": "review"
    }

def conditional_edge_routing(state: ResearchState) -> str:
    """Determine the next step based on the critic's approval."""
    if state.get("is_approved", False):
        return "approve"
    return "revise"
