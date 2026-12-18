"""The LangGraph workflow.

    plan -> review_plan -> research -> analyst -> writer -> critic -> finalize
                 |            ^                     ^          |
                 v            |  missing info       |  writing |
               (END)          +---------------------+----------+

* review_plan pauses the run with interrupt() when a person wants to approve the plan.
* critic checks citations in code first; only a draft that passes gets an LLM review.
  Missing information sends the run back to research, writing problems back to the writer.
* With a checkpointer, every step is saved, so a crashed run resumes where it stopped.
"""

import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import prompts
from .citations import check, normalize, render_sources
from .config import Settings
from .llm import LLM
from .schemas import CriticReview, Findings, ResearchPlan
from .sources import SearchProvider


class ResearchState(TypedDict, total=False):
    topic: str
    instructions: str
    review_plan: bool
    plan: dict
    plan_status: str  # auto | approved | rejected
    queries_done: list[str]
    sources: list[dict]
    initial_source_count: int
    findings: list[dict]
    dropped_findings: int
    gaps: list[str]
    draft: str
    drafts: int
    critique: dict
    revisions: int
    report: str
    quality: dict
    status: str
    log: Annotated[list[str], operator.add]


@dataclass
class Deps:
    llm: LLM
    search: SearchProvider
    settings: Settings


def _task(state: ResearchState) -> str:
    text = f"Topic: {state['topic']}"
    if state.get("instructions"):
        text += f"\nInstructions: {state['instructions']}"
    return text


def _questions(state: ResearchState) -> str:
    return "\n".join(f"- {q}" for q in state["plan"]["questions"])


def write_report(
    llm: LLM,
    state: ResearchState,
    *,
    findings: list[dict] | None,
    previous: str | None = None,
    feedback: str | None = None,
) -> str:
    """The Writer. Also used on its own by the single-call baseline in the evaluation."""
    parts = [_task(state), f"Research questions:\n{_questions(state)}"]
    if findings:
        parts.append(
            "Findings from the Analyst:\n"
            + "\n".join(
                f"- {f['claim']} " + "".join(f"[S{i}]" for i in f["source_ids"]) for f in findings
            )
        )
    parts.append(f"Sources:\n{prompts.source_block(state['sources'])}")
    if previous:
        parts.append(
            f"Your previous draft:\n{previous}\n\nRevise it. Reviewer feedback:\n{feedback}"
        )
    else:
        parts.append("Write the report.")
    return llm.text(prompts.WRITER, "\n\n".join(parts), role="writer").strip()


def build_graph(deps: Deps, checkpointer: Any = None):
    llm, search, cfg = deps.llm, deps.search, deps.settings

    def plan(state: ResearchState) -> dict:
        p = llm.json(prompts.PLANNER, _task(state), ResearchPlan, role="planner")
        return {
            "plan": p.model_dump(),
            "revisions": 0,
            "drafts": 0,
            "sources": [],
            "queries_done": [],
            "status": "running",
            "log": [f"plan: {len(p.questions)} questions, {len(p.search_queries)} queries"],
        }

    def review_plan(state: ResearchState) -> dict:
        if not state.get("review_plan"):
            return {"plan_status": "auto"}
        decision = interrupt({"plan": state["plan"]})  # resumes with Command(resume=decision)
        if not decision.get("approve"):
            return {
                "plan_status": "rejected",
                "status": "rejected",
                "log": ["review_plan: rejected by reviewer"],
            }
        plan = dict(state["plan"])
        for key in ("questions", "search_queries"):
            if decision.get(key):
                plan[key] = list(decision[key])
        return {"plan": plan, "plan_status": "approved", "log": ["review_plan: approved"]}

    def research(state: ResearchState) -> dict:
        first = not state.get("sources")
        queries = (
            state["plan"]["search_queries"]
            if first
            else state.get("critique", {}).get("missing_topics", [])
        )
        done = list(state.get("queries_done", []))
        sources = list(state.get("sources", []))
        seen = {s["key"] for s in sources}
        failed = []
        for q in queries:
            if q in done or len(sources) >= cfg.max_sources:
                continue
            done.append(q)
            try:
                hits = search.search(q, cfg.results_per_query)
            except Exception as exc:  # one bad query should not sink the run
                failed.append(f"{q!r}: {type(exc).__name__}")
                continue
            for p in hits:
                if p.key not in seen and len(sources) < cfg.max_sources:
                    seen.add(p.key)
                    sources.append(p.model_dump() | {"id": len(sources) + 1})
        if not sources:
            raise RuntimeError(f"research found no sources (failed: {failed or 'none'})")
        added = len(sources) - len(state.get("sources", []))
        out: dict = {
            "sources": sources,
            "queries_done": done,
            "log": [
                f"research: +{added} sources ({len(sources)} total)"
                + (f", {len(failed)} searches failed" if failed else "")
            ],
        }
        if first:
            out["initial_source_count"] = len(sources)
        return out

    def analyst(state: ResearchState) -> dict:
        user = (
            f"{_task(state)}\n\nResearch questions:\n{_questions(state)}\n\n"
            f"Sources:\n{prompts.source_block(state['sources'])}"
        )
        result = llm.json(prompts.ANALYST, user, Findings, role="analyst")
        ids = {s["id"] for s in state["sources"]}
        kept, dropped = [], 0
        for f in result.findings:
            valid = [i for i in f.source_ids if i in ids]
            if valid:
                kept.append({"claim": f.claim, "source_ids": valid})
            else:
                dropped += 1  # a finding with no real source is not a finding
        return {
            "findings": kept,
            "gaps": result.gaps,
            "dropped_findings": dropped,
            "log": [
                f"analyst: {len(kept)} findings"
                + (f", dropped {dropped} without a valid source" if dropped else "")
            ],
        }

    def writer(state: ResearchState) -> dict:
        critique = state.get("critique") or {}
        revising = state.get("drafts", 0) > 0
        draft = write_report(
            llm,
            state,
            findings=state.get("findings"),
            previous=state.get("draft") if revising else None,
            feedback=critique.get("feedback") if revising else None,
        )
        n = state.get("drafts", 0) + 1
        return {
            "draft": draft,
            "drafts": n,
            "log": [f"writer: draft {n}, {len(draft.split())} words"],
        }

    def critic(state: ResearchState) -> dict:
        ids = {s["id"] for s in state["sources"]}
        rep = check(state["draft"], ids)
        issues = []
        if rep.invalid_citations:
            issues.append(
                f"Cites sources that do not exist: {rep.invalid_ids}. Use only S1-S{max(ids)}."
            )
        if rep.coverage < cfg.min_citation_coverage:
            examples = "\n".join(f"  - {s}" for s in rep.uncited_examples)
            issues.append(
                f"Only {rep.cited_sentences}/{rep.sentences} sentences cite a source. "
                f"Cite or remove these:\n{examples}"
            )
        if rep.words < cfg.min_words:
            issues.append(f"Too short ({rep.words} words); cover every research question.")

        review = None
        if issues:  # mechanical problems: no need to spend an LLM call
            route, feedback, missing = "rewrite", "\n".join(issues), []
        else:
            user = (
                f"{_task(state)}\n\nResearch questions:\n{_questions(state)}\n\n"
                f"Sources:\n{prompts.source_block(state['sources'], 500)}\n\n"
                f"Draft report:\n{state['draft']}"
            )
            review = llm.json(prompts.CRITIC, user, CriticReview, role="critic")
            missing = [
                q for q in review.missing_topics[:3] if q not in state.get("queries_done", [])
            ]
            feedback = review.feedback
            route = (
                "approve"
                if review.approved
                else "research_more"
                if missing and len(ids) < cfg.max_sources
                else "rewrite"
            )

        revisions = state.get("revisions", 0)
        unresolved = route != "approve" and revisions >= cfg.max_revisions
        if route != "approve" and not unresolved:
            revisions += 1
        critique = {
            "route": "finalize" if unresolved else route,
            "feedback": feedback,
            "missing_topics": missing,
            "code_issues": issues,
            "llm_approved": review.approved if review else None,
            "unresolved": unresolved,
            "citations": rep.as_dict(),
        }
        note = route if not unresolved else f"{route} (revision limit reached, finalizing)"
        return {
            "critique": critique,
            "revisions": revisions,
            "log": [f"critic: {note}" + (f" — {issues[0][:80]}" if issues else "")],
        }

    def finalize(state: ResearchState) -> dict:
        ids = {s["id"] for s in state["sources"]}
        draft = normalize(state["draft"])
        rep = check(draft, ids)
        critique = state.get("critique", {})
        quality = {
            "approved": critique.get("route") == "approve",
            "unresolved_feedback": critique.get("feedback") if critique.get("unresolved") else "",
            "revisions": state.get("revisions", 0),
            "drafts": state.get("drafts", 0),
            "sources": len(state["sources"]),
            "citations": rep.as_dict(),
        }
        return {
            "report": render_sources(draft, state["sources"]),
            "quality": quality,
            "status": "completed",
            "log": [f"finalize: coverage {rep.coverage:.0%}, validity {rep.validity:.0%}"],
        }

    g = StateGraph(ResearchState)
    for name, fn in [
        ("plan", plan),
        ("review_plan", review_plan),
        ("research", research),
        ("analyst", analyst),
        ("writer", writer),
        ("critic", critic),
        ("finalize", finalize),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "review_plan")
    g.add_conditional_edges(
        "review_plan",
        lambda s: END if s.get("plan_status") == "rejected" else "research",
        ["research", END],
    )
    g.add_edge("research", "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges(
        "critic",
        lambda s: {
            "approve": "finalize",
            "finalize": "finalize",
            "rewrite": "writer",
            "research_more": "research",
        }[s["critique"]["route"]],
        ["finalize", "writer", "research"],
    )
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def initial_state(topic: str, instructions: str = "", review_plan: bool = False) -> dict:
    return {
        "topic": topic,
        "instructions": instructions or "",
        "review_plan": review_plan,
        "log": [],
    }
