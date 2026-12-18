"""A small LLM client: plain text or validated JSON, with rate-limit handling and usage counts."""

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def text(self, system: str, user: str, *, role: str) -> str: ...

    def json(self, system: str, user: str, schema: type[T], *, role: str) -> T: ...


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_role: dict[str, int] = field(default_factory=dict)

    def add(self, role: str, prompt: int, completion: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.by_role[role] = self.by_role.get(role, 0) + 1


def extract_json(text: str) -> str:
    """Models often wrap JSON in ```json fences or add a sentence around it."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON object in the reply")
    end = max(text.rfind("}"), text.rfind("]"))
    return text[start : end + 1]


def parse_json(text: str, schema: type[T]) -> T:
    return schema.model_validate(json.loads(extract_json(text)))


class BaseLLM:
    """Shared JSON handling: one repair attempt that shows the model its own error."""

    usage: Usage

    def _complete(self, system: str, user: str, role: str) -> str:
        raise NotImplementedError

    def text(self, system: str, user: str, *, role: str) -> str:
        return self._complete(system, user, role)

    def json(self, system: str, user: str, schema: type[T], *, role: str) -> T:
        shape = json.dumps(schema.model_json_schema())
        system = f"{system}\n\nReply with only a JSON object matching this JSON schema:\n{shape}"
        reply = self._complete(system, user, role)
        try:
            return parse_json(reply, schema)
        except (ValueError, ValidationError) as exc:
            repair = (
                f"{user}\n\nYour previous reply was not valid: {str(exc)[:500]}\n"
                "Reply again with only the corrected JSON object."
            )
            reply = self._complete(system, repair, role)
            try:
                return parse_json(reply, schema)
            except (ValueError, ValidationError) as exc2:
                raise LLMError(f"{role}: invalid JSON after one repair: {exc2}") from exc2


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, settings: Settings, max_rate_limit_waits: int = 6):
        from openai import OpenAI

        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed",
            max_retries=2,
            timeout=120,
        )
        self.model = settings.llm_model
        self.min_interval = settings.llm_min_interval
        self.max_rate_limit_waits = max_rate_limit_waits
        self.usage = Usage()
        self._lock = threading.Lock()
        self._last_call = 0.0

    def _throttle(self) -> None:
        with self._lock:
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _complete(self, system: str, user: str, role: str) -> str:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )

        # Rate limits and temporary provider outages (429, 5xx, dropped connections) are
        # waited out with growing pauses; anything else is a real error and raised at once.
        transient = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)
        for attempt in range(self.max_rate_limit_waits + 1):
            self._throttle()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                break
            except transient as exc:
                if attempt == self.max_rate_limit_waits:
                    raise LLMError(f"{type(exc).__name__} {attempt + 1} times: {exc}") from exc
                time.sleep(min(60, 10 * (attempt + 1)))
        u = resp.usage
        self.usage.add(role, u.prompt_tokens if u else 0, u.completion_tokens if u else 0)
        content = resp.choices[0].message.content
        if not content:
            raise LLMError(f"{role}: empty reply")
        return content
