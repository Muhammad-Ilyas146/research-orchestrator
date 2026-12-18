"""Does the multi-agent loop beat a single LLM call?

For each topic the full graph runs (plan -> research -> analyst -> writer -> critic loop).
The baseline then writes a report in ONE call from the same plan and the same first-round
sources, with no analyst and no critic. Both reports are scored the same way:

  coverage     share of sentences that cite a source          (checked in code)
  validity     share of citations that point to a real source  (checked in code)
  supported    share of sampled cited sentences the cited text actually supports
               (LLM judge, up to 12 sentences per report)

    python -m eval.run                  # all topics
    python -m eval.run --limit 2        # quick check
Progress is saved after each topic, so a run stopped by a rate limit continues next time.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from research_orchestrator import prompts
from research_orchestrator.citations import check, cited_ids, normalize, sentences
from research_orchestrator.config import get_settings
from research_orchestrator.graph import Deps, build_graph, initial_state, write_report
from research_orchestrator.llm import LLMError, OpenAICompatibleLLM
from research_orchestrator.schemas import Verdicts
from research_orchestrator.sources import WikipediaSearch

TOPICS = Path("eval/topics.jsonl")
PROGRESS = Path(".cache/eval-progress.json")
RESULTS = Path("eval/results/eval.json")
SAMPLE = 12


def judge(llm, report: str, sources: list[dict]) -> dict:
    by_id = {s["id"]: s for s in sources}
    cited = [s for s in sentences(report) if any(i in by_id for i in cited_ids(s))]
    if not cited:
        return {"judged": 0, "supported": 0, "partial": 0, "unsupported": 0, "examples": []}
    step = max(1, len(cited) / SAMPLE)
    sample = [cited[int(i * step)] for i in range(min(SAMPLE, len(cited)))]
    blocks = []
    for n, sent in enumerate(sample, 1):
        texts = "\n".join(
            f"[S{i}] {by_id[i]['text'][:900]}" for i in dict.fromkeys(cited_ids(sent)) if i in by_id
        )
        blocks.append(f"Sentence {n}: {sent}\nCited source text:\n{texts}")
    result = llm.json(prompts.JUDGE, "\n\n".join(blocks), Verdicts, role="judge")
    counts = {"supported": 0, "partial": 0, "unsupported": 0}
    examples = []
    for v in result.verdicts:
        key = v.verdict.strip().lower()
        if key in counts and 1 <= v.index <= len(sample):
            counts[key] += 1
            if key == "unsupported":
                examples.append(sample[v.index - 1])
    return {"judged": sum(counts.values()), **counts, "examples": examples[:3]}


def score(llm, report: str, sources: list[dict], seconds: float, calls: int) -> dict:
    rep = check(report, {s["id"] for s in sources})
    return {
        "coverage": rep.coverage,
        "validity": rep.validity,
        "words": rep.words,
        "invalid_citations": rep.invalid_citations,
        "seconds": round(seconds, 1),
        "llm_calls": calls,
        "judge": judge(llm, report, sources),
    }


def run_topic(llm, graph, t: dict) -> dict:
    start, calls0 = time.monotonic(), llm.usage.calls
    state = graph.invoke(initial_state(t["topic"], t["instructions"]), {"recursion_limit": 40})
    graph_seconds, graph_calls = time.monotonic() - start, llm.usage.calls - calls0
    graph_report = normalize(state["draft"])

    base_state = state | {"sources": state["sources"][: state["initial_source_count"]]}
    start = time.monotonic()
    base_report = normalize(write_report(llm, base_state, findings=None))
    base_seconds = time.monotonic() - start

    q = state["quality"]
    return {
        "id": t["id"],
        "graph": score(llm, graph_report, state["sources"], graph_seconds, graph_calls)
        | {
            "approved": q["approved"],
            "revisions": q["revisions"],
            "sources": q["sources"],
            "log": state["log"],
        },
        # planner + one writer call; research is shared with the graph run
        "single_call": score(llm, base_report, base_state["sources"], base_seconds, 2)
        | {"sources": len(base_state["sources"])},
    }


def summarize(rows: list[dict]) -> dict:
    out = {}
    for mode in ("single_call", "graph"):
        rs = [r[mode] for r in rows]
        judged = sum(r["judge"]["judged"] for r in rs)
        out[mode] = {
            "coverage": statistics.mean(r["coverage"] for r in rs),
            "validity": statistics.mean(r["validity"] for r in rs),
            "invalid_citations": sum(r["invalid_citations"] for r in rs),
            "supported": sum(r["judge"]["supported"] for r in rs) / judged if judged else 0,
            "partial": sum(r["judge"]["partial"] for r in rs) / judged if judged else 0,
            "unsupported": sum(r["judge"]["unsupported"] for r in rs) / judged if judged else 0,
            "judged_sentences": judged,
            "words": statistics.mean(r["words"] for r in rs),
            "sources": statistics.mean(r["sources"] for r in rs),
            "llm_calls": statistics.mean(r["llm_calls"] for r in rs),
            "seconds": statistics.mean(r["seconds"] for r in rs),
        }
    g = [r["graph"] for r in rows]
    out["graph"] |= {
        "approved_by_critic": sum(r["approved"] for r in g),
        "revisions": statistics.mean(r["revisions"] for r in g),
    }
    return out


def table(s: dict, n: int) -> str:
    a, b = s["single_call"], s["graph"]
    pct = lambda x: f"{x:.0%}"  # noqa: E731
    rows = [
        ("Sentences that cite a source", pct(a["coverage"]), pct(b["coverage"])),
        ("Citations pointing to a real source", pct(a["validity"]), pct(b["validity"])),
        (
            "Cited sentences supported by the source (judge)",
            pct(a["supported"]),
            pct(b["supported"]),
        ),
        ("... partly supported", pct(a["partial"]), pct(b["partial"])),
        ("... not supported", pct(a["unsupported"]), pct(b["unsupported"])),
        ("Words per report", f"{a['words']:.0f}", f"{b['words']:.0f}"),
        ("Sources per report", f"{a['sources']:.1f}", f"{b['sources']:.1f}"),
        ("LLM calls per report", f"{a['llm_calls']:.1f}", f"{b['llm_calls']:.1f}"),
        ("Seconds per report", f"{a['seconds']:.0f}", f"{b['seconds']:.0f}"),
    ]
    lines = [f"| {n} topics | Single LLM call | Multi-agent graph |", "|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} |" for r in rows]
    lines.append(
        f"| Approved by the critic | – | {b['approved_by_critic']}/{n} "
        f"(avg {b['revisions']:.1f} revisions) |"
    )
    return "\n".join(lines)


def per_topic(rows: list[dict]) -> str:
    def cell(r: dict) -> str:
        j = r["judge"]
        return f"{r['coverage']:.0%} cited, {j['supported']}/{j['judged']} supported"

    lines = ["| Topic | Single LLM call | Multi-agent graph | Critic |", "|---|---|---|---|"]
    for r in rows:
        g = r["graph"]
        verdict = "approved" if g["approved"] else "revision limit"
        lines.append(
            f"| {r['id']} | {cell(r['single_call'])} | {cell(g)} | {verdict}, "
            f"{g['revisions']} revision(s) |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    settings = get_settings()
    llm = OpenAICompatibleLLM(settings)
    graph = build_graph(Deps(llm, WikipediaSearch(), settings))
    topics = [json.loads(x) for x in TOPICS.read_text().splitlines() if x.strip()]
    topics = topics[: args.limit] if args.limit else topics

    PROGRESS.parent.mkdir(exist_ok=True)
    done = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}
    done = {k: v for k, v in done.items() if v.get("model") == settings.llm_model}
    for t in topics:
        if t["id"] in done:
            print(f"{t['id']}: cached")
            continue
        try:
            row = run_topic(llm, graph, t)
        except LLMError as exc:
            print(f"{t['id']}: stopped ({exc}); progress saved, run again to continue")
            break
        done[t["id"]] = row | {"model": settings.llm_model}
        PROGRESS.write_text(json.dumps(done, indent=2))
        gr, sc = row["graph"], row["single_call"]
        print(
            f"{t['id']}: graph cov {gr['coverage']:.0%} sup "
            f"{gr['judge']['supported']}/{gr['judge']['judged']} | single cov "
            f"{sc['coverage']:.0%} sup {sc['judge']['supported']}/{sc['judge']['judged']}"
        )

    rows = [done[t["id"]] for t in topics if t["id"] in done]
    if len(rows) < len(topics):
        raise SystemExit(f"{len(rows)}/{len(topics)} topics done")
    s = summarize(rows)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(
        json.dumps({"model": settings.llm_model, "summary": s, "rows": rows}, indent=2)
    )
    print("\n" + table(s, len(rows)))
    print("\n" + per_topic(rows))
    print(f"\nLLM calls in this run, including judging: {llm.usage.calls}")


if __name__ == "__main__":
    main()
