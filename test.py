import asyncio
from graph.workflow import run_research_workflow
import sys

async def main():
    topic = "The history and impact of the James Webb Space Telescope"
    instructions = "Focus on the engineering challenges and the most significant discoveries so far."
    
    print(f"Starting research for topic: '{topic}'")
    
    try:
        final_state = await run_research_workflow(topic, instructions)
        
        print("\n\n" + "="*50)
        print("RESEARCH WORKFLOW COMPLETED")
        print("="*50)
        
        print("\n--- FINAL REPORT ---")
        print(final_state.get("final_report", "No report generated."))
        
        print("\n--- TOTAL ITERATIONS ---")
        print(final_state.get("iteration_count", 0))
        
    except Exception as e:
        print(f"Workflow failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
