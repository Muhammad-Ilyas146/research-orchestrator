"""Command line: python -m research_orchestrator "topic" [--instructions ...] [--review-plan]"""

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings
from .graph import Deps
from .llm import OpenAICompatibleLLM
from .service import InlineExecutor, Orchestrator
from .sources import make_search


def main() -> int:
    ap = argparse.ArgumentParser(description="Research a topic and write a cited report.")
    ap.add_argument("topic")
    ap.add_argument("--instructions", default="")
    ap.add_argument("--review-plan", action="store_true", help="approve the plan before research")
    ap.add_argument("--docs", type=Path, help="research a folder of .md/.txt files, not Wikipedia")
    ap.add_argument("--out", type=Path, help="write the report here")
    args = ap.parse_args()

    settings = get_settings()
    if args.docs:
        settings = settings.model_copy(update={"search_provider": "local", "docs_dir": args.docs})
    llm = OpenAICompatibleLLM(settings)
    orch = Orchestrator(
        Deps(llm, make_search(settings), settings), settings.db_path, executor=InlineExecutor()
    )

    job_id = orch.start(args.topic, args.instructions, args.review_plan)
    view = orch.view(job_id)
    if view["status"] == "awaiting_approval":
        print(json.dumps(view["plan"], indent=2))
        answer = input("Approve this plan? [y/N] ").strip().lower()
        orch.decide_plan(job_id, {"approve": answer == "y"})
        view = orch.view(job_id)

    print("\n".join(view["progress"]), file=sys.stderr)
    if view["status"] != "completed":
        print(f"job {job_id}: {view['status']} {view['error'] or ''}", file=sys.stderr)
        return 1
    if args.out:
        args.out.write_text(view["report"])
        print(f"report written to {args.out}", file=sys.stderr)
    else:
        print(view["report"])
    print(json.dumps(view["quality"], indent=2), file=sys.stderr)
    print(f"LLM calls: {llm.usage.calls}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
