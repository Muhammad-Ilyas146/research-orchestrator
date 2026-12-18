from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Any OpenAI-compatible endpoint: OpenAI, Gemini, Groq, or a local Ollama server
    # (LLM_BASE_URL=http://localhost:11434/v1, LLM_MODEL=llama3.1).
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_min_interval: float = 0.0  # seconds between calls, for free-tier rate limits

    # Where the Researcher looks: "wikipedia" (no key needed) or "local" (a folder of
    # .md/.txt files, e.g. a customer's internal docs).
    search_provider: str = "wikipedia"
    docs_dir: Path = Path("docs")
    results_per_query: int = 3
    max_sources: int = 18

    max_revisions: int = 2
    min_words: int = 250
    min_citation_coverage: float = 0.85

    data_dir: Path = Path("data")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "orchestrator.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
