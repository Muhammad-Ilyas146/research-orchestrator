from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    questions: list[str] = Field(
        description="3-5 questions the report must answer", min_length=1, max_length=6
    )
    search_queries: list[str] = Field(
        description="3-6 short search queries (a few words each)", min_length=1, max_length=8
    )


class Finding(BaseModel):
    claim: str = Field(description="One factual statement, in your own words")
    source_ids: list[int] = Field(description="Ids of the sources that state it, e.g. [3, 7]")


class Findings(BaseModel):
    findings: list[Finding]
    gaps: list[str] = Field(
        default_factory=list, description="Plan questions the sources do not answer"
    )


class CriticReview(BaseModel):
    approved: bool
    feedback: str = Field(description="What to change, specific and short; empty if approved")
    missing_topics: list[str] = Field(
        default_factory=list,
        description="Up to 3 search queries for information the report needs but the sources "
        "lack. Leave empty if the problem is only the writing.",
    )


class Verdict(BaseModel):
    index: int
    verdict: str = Field(description="supported, partial or unsupported")


class Verdicts(BaseModel):
    verdicts: list[Verdict]
