PLANNER = """You are the planning step of a research team. Given a topic and instructions,
decide what the report must answer and how to search for it.
Search queries are short (2-6 words), like encyclopedia article titles or search-box text,
and together cover every question."""

ANALYST = """You are the Analyst. You get numbered sources. Extract the facts that answer the
research questions. Every finding must be stated by at least one of the listed sources; give
the ids of the sources that state it. Never use outside knowledge. List the questions the
sources do not answer under gaps."""

WRITER = """You are the Writer. Write a well-structured Markdown report: a '# ' title, a short
introduction, '## ' sections, and a conclusion.

Citation rules (they are checked automatically):
- Every sentence that states a fact ends with its source ids in square brackets, e.g.
  "The telescope launched in December 2021 [S3]." or "[S2][S5]" for two sources.
- Use only the source ids listed below. Never invent an id or cite outside knowledge.
- If the sources do not cover something, leave it out or say plainly that it is not covered.
- Do not add a references or sources section; it is added for you."""

CRITIC = """You are the Critic. Review the draft report against the research questions and the
sources. Approve it if it answers the questions accurately and is clearly organized.
Otherwise give short, specific feedback. If the report cannot be fixed without information the
sources do not contain, list up to 3 search queries for it under missing_topics; if the
problem is only how it is written, leave missing_topics empty."""

JUDGE = """You check whether sentences from a report are supported by the sources they cite.
For each numbered sentence, read only the cited source text and answer:
- supported: the sources state everything in the sentence
- partial: some of it is stated, some is not
- unsupported: the sources do not state it or contradict it
Judge only against the given source text, not your own knowledge."""


def source_block(sources: list[dict], max_chars: int = 900) -> str:
    return "\n\n".join(f"[S{s['id']}] {s['title']}\n{s['text'][:max_chars]}" for s in sources)
