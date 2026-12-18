"""Citation checks done in code, not by an LLM: are citations real, and is every claim cited?"""

import re
from dataclasses import asdict, dataclass

CITE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S?\d+)*)\]")
_ID = re.compile(r"\d+")
# "...in 2021. [S3]" -> "...in 2021 [S3]." so the citation stays with its sentence
_TRAILING = re.compile(r"([.!?])((?:\s*\[S\d+(?:\s*[,;]\s*S?\d+)*\])+)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[*])")


def normalize(markdown: str) -> str:
    return _TRAILING.sub(lambda m: m.group(2) + m.group(1), markdown)


def cited_ids(text: str) -> list[int]:
    return [int(n) for m in CITE.finditer(text) for n in _ID.findall(m.group(1))]


def sentences(markdown: str) -> list[str]:
    """Body sentences: headings, rules, tables and the sources list are not claims."""
    out = []
    for line in normalize(markdown).splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "|", "---", "```")):
            continue
        if re.match(r"^\*\*[^*]+\*\*:?$", line):  # a bold label on its own line
            continue
        line = re.sub(r"^([-*+]|\d+\.)\s+", "", line)
        for s in _SENTENCE_END.split(line):
            s = s.strip()
            if len(re.findall(r"[A-Za-z]+", CITE.sub("", s))) >= 4:
                out.append(s)
    return out


@dataclass
class CitationReport:
    sentences: int
    cited_sentences: int
    citations: int
    invalid_citations: int
    invalid_ids: list[int]
    uncited_examples: list[str]
    words: int

    @property
    def coverage(self) -> float:
        return self.cited_sentences / self.sentences if self.sentences else 0.0

    @property
    def validity(self) -> float:
        if not self.citations:
            return 0.0
        return (self.citations - self.invalid_citations) / self.citations

    def as_dict(self) -> dict:
        return asdict(self) | {
            "coverage": round(self.coverage, 3),
            "validity": round(self.validity, 3),
        }


def check(markdown: str, source_ids: set[int]) -> CitationReport:
    sents = sentences(markdown)
    all_ids = cited_ids(normalize(markdown))
    invalid = [i for i in all_ids if i not in source_ids]
    cited = [s for s in sents if any(i in source_ids for i in cited_ids(s))]
    uncited = [s for s in sents if not any(i in source_ids for i in cited_ids(s))]
    return CitationReport(
        sentences=len(sents),
        cited_sentences=len(cited),
        citations=len(all_ids),
        invalid_citations=len(invalid),
        invalid_ids=sorted(set(invalid)),
        uncited_examples=uncited[:5],
        words=len(re.findall(r"[A-Za-z0-9']+", CITE.sub("", markdown))),
    )


def render_sources(markdown: str, sources: list[dict]) -> str:
    """Append the list of sources the report actually cites."""
    used = set(cited_ids(markdown))
    lines = [f"- [S{s['id']}] {s['title']} — {s['url']}" for s in sources if s["id"] in used]
    if not lines:
        return markdown
    return markdown.rstrip() + "\n\n## Sources\n\n" + "\n".join(lines) + "\n"
