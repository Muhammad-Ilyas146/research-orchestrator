import operator
from typing import Annotated, TypedDict, List, Dict, Any

class ResearchState(TypedDict):
    # Core identifying info
    session_id: str
    topic: str
    instructions: str
    
    # State tracking
    current_phase: str
    iteration_count: int
    
    # Accumulators
    # Annotated with operator.add means these will be appended to across graph nodes
    research_data: Annotated[List[str], operator.add]
    analysis_points: Annotated[List[str], operator.add]
    critiques: Annotated[List[str], operator.add]
    
    # Replaced at each relevant step
    draft_report: str
    final_report: str
    is_approved: bool
