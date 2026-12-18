"""Where the Researcher gets evidence: Wikipedia or a folder of local documents.

Both providers return passages (a few hundred characters each), ranked against the query
with BM25, so the Writer cites a specific passage rather than a whole article.
"""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel

from .config import Settings

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "research-orchestrator/0.2 "
    "(https://github.com/Muhammad-Ilyas146/Multi-Agent-Research-Orchestrator-)"
)
SKIP_SECTIONS = {
    "references",
    "external links",
    "see also",
    "further reading",
    "notes",
    "bibliography",
    "sources",
    "citations",
    "footnotes",
}
STOPWORDS = set(
    "a an and are as at be by for from has have how in is it its of on or that the this to "
    "was were what when where which who why will with".split()
)


class Passage(BaseModel):
    title: str  # "Article — Section" or "file.md — Heading"
    url: str
    text: str
    key: str  # stable identity, used to avoid citing the same passage twice


class Source(Passage):
    id: int


class SearchProvider(Protocol):
    def search(self, query: str, k: int) -> list[Passage]: ...


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def rank(query: str, passages: list[Passage], k: int) -> list[Passage]:
    """BM25 over the candidate passages (k1=1.5, b=0.75)."""
    if not passages:
        return []
    docs = [tokenize(p.title + " " + p.text) for p in passages]
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    q = set(tokenize(query))
    scores = []
    for d in docs:
        tf = Counter(d)
        score = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (0.25 + 0.75 * len(d) / avg_len))
        scores.append(score)
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    return [passages[i] for i in order[:k] if scores[i] > 0]


def chunk(text: str, max_chars: int = 700) -> list[str]:
    """Split on paragraphs, merging short ones, so each passage reads on its own."""
    chunks, current = [], ""
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        if current and len(current) + len(para) > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current}\n{para}".strip()
        while len(current) > max_chars * 1.6:  # one very long paragraph
            cut = current.rfind(". ", 0, max_chars) + 1 or max_chars
            chunks.append(current[:cut].strip())
            current = current[cut:].strip()
    if current:
        chunks.append(current)
    return chunks


def sections(text: str, heading: re.Pattern) -> list[tuple[str, str]]:
    """Split a document into (section heading, body) pairs."""
    out, name, body = [], "", []
    for line in text.splitlines():
        m = heading.match(line)
        if m:
            out.append((name, "\n".join(body)))
            name, body = m.group(1).strip(), []
        else:
            body.append(line)
    out.append((name, "\n".join(body)))
    return [(n, b) for n, b in out if b.strip()]


class WikipediaSearch:
    """MediaWiki search + plain-text extracts. No API key; please keep the request rate low."""

    def __init__(self, client: httpx.Client | None = None, pages_per_query: int = 3):
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True
        )
        self.pages_per_query = pages_per_query

    def _get(self, **params) -> dict:
        params |= {"format": "json", "formatversion": 2}
        resp = self.client.get(WIKI_API, params=params)
        resp.raise_for_status()
        return resp.json()

    def _article(self, title: str) -> list[Passage]:
        data = self._get(action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
        page = data["query"]["pages"][0]
        text = page.get("extract") or ""
        url = "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_")
        out = []
        for section, body in sections(text, re.compile(r"^=+\s*(.*?)\s*=+$")):
            if section.lower() in SKIP_SECTIONS:
                continue
            label = page["title"] + (f" — {section}" if section else "")
            for i, piece in enumerate(chunk(body)):
                out.append(Passage(title=label, url=url, text=piece, key=f"{url}#{section}#{i}"))
        return out

    def search(self, query: str, k: int) -> list[Passage]:
        hits = self._get(
            action="query", list="search", srsearch=query, srlimit=self.pages_per_query
        )["query"]["search"]
        candidates = [p for hit in hits for p in self._article(hit["title"])]
        return rank(query, candidates, k)


class LocalDocsSearch:
    """Search a folder of .md / .txt files, e.g. a customer's internal documentation."""

    def __init__(self, folder: Path):
        self.passages: list[Passage] = []
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".md", ".txt"})
        if not files:
            raise FileNotFoundError(f"no .md or .txt files in {folder}")
        for path in files:
            rel = path.relative_to(folder).as_posix()
            for section, body in sections(path.read_text(), re.compile(r"^#+\s+(.*)$")):
                label = rel + (f" — {section}" if section else "")
                for i, piece in enumerate(chunk(body)):
                    self.passages.append(
                        Passage(title=label, url=rel, text=piece, key=f"{rel}#{section}#{i}")
                    )

    def search(self, query: str, k: int) -> list[Passage]:
        return rank(query, self.passages, k)


def make_search(settings: Settings) -> SearchProvider:
    if settings.search_provider == "wikipedia":
        return WikipediaSearch()
    if settings.search_provider == "local":
        return LocalDocsSearch(settings.docs_dir)
    raise ValueError(f"unknown SEARCH_PROVIDER {settings.search_provider!r}")
