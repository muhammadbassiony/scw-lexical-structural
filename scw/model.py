"""
The model: one chat model behind an OpenAI-compatible API (OpenRouter, or a local Ollama), named in .env and
frozen in each run's run.json.

    complete(client, settings, prompt)
    → Completion(task_id=…, condition="bm25-1024", text="    y = 2\n", finish_reason="stop", cost=0.0002,
                 provider="DeepInfra", error=None, …)
"""

import os
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from openai import OpenAI, omit
from pydantic import BaseModel, ConfigDict, ValidationError

from .prompts import SYSTEM_PROMPT, Prompt

TIMEOUT_SECONDS = 120
# The library's own retries, so fewer calls are left for a resume. Backoff alone waits about 45 to 55 s over 10,
# enough to outlast a per-minute rate limit; a server's Retry-After of up to 2 min each is honoured instead, and each
# attempt may run to the timeout, so one stuck call can hold a worker for many minutes.
MAX_RETRIES = 10
TEMPERATURE = 0  # greedy decoding


class ModelSettings(BaseModel):
    """Everything besides the prompt that shapes an answer."""

    model_config = ConfigDict(extra="forbid")

    name: str  # the server's model id
    tokenizer: str  # Hugging Face repo of the tokenizer.json that counts this model's tokens
    temperature: float
    seed: int | None = None  # None = not sent
    service_tier: str | None = None
    system_prompt: str
    # OpenRouter provider slug every call must use; None = OpenRouter picks one per call.
    provider: str | None = None

    @classmethod
    def from_env(cls) -> Self:
        return cls(name=os.environ["MODEL_NAME"], tokenizer=os.environ["MODEL_TOKENIZER"],
                   temperature=TEMPERATURE, system_prompt=SYSTEM_PROMPT,
                   provider=os.environ.get("PROVIDER") or None, service_tier=os.environ.get("SERVICE_TIER") or None)

    def extra_body(self) -> dict[str, object]:
        """OpenRouter's request fields beyond the OpenAI ones."""
        # Thinking tokens would use up the small output limit.
        body: dict[str, object] = {"reasoning": {"effort": "none"}}
        if self.provider:
            # Only this provider, and only if it supports every parameter sent: a
            # fallback would mix providers within a run. Such a call fails instead and is retried on resume.
            # https://openrouter.ai/docs/guides/routing/provider-selection
            body["provider"] = {"order": [self.provider], "allow_fallbacks": False, "require_parameters": True}
        if self.service_tier:
            body["service_tier"] = self.service_tier
        return body


class Completion(BaseModel):
    """One model call, successful or not: one line of completions.jsonl."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    condition: str
    created: datetime
    text: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost: float | None  # USD, as OpenRouter reports it
    provider: str | None  # the provider OpenRouter routed the call to; None from other servers
    seconds: float
    error: str | None  # None = success


def read_completions(path: Path) -> list[Completion]:
    """
    Every model call saved in a run's completions.jsonl, in the order made: one `Completion` per line, as JSON.

    Used when a run starts or resumes (to find the calls still to make) and by the report (to score the answers
    and count what was spent). Only an unterminated last line (a write cut off by an interruption) is ignored;
    any other invalid line stops the run, as skipping it would repeat calls already paid for.
    """
    if not path.exists():
        return []
    *lines, _unterminated = path.read_text().split("\n")
    completions = []
    for number, line in enumerate(lines, start=1):
        try:
            completions.append(Completion.model_validate_json(line))
        except ValidationError as error:
            raise SystemExit(f"{path}:{number} is not a valid completion; fix or remove that line.\n{error}") from error
    return completions


def openai_client() -> OpenAI:
    """
    The server and key come from OPENAI_BASE_URL and OPENAI_API_KEY in .env: OpenRouter or a local Ollama.
    """
    return OpenAI(timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES)


def complete(client: OpenAI, settings: ModelSettings, prompt: Prompt) -> Completion:
    """
    Ask for one completion. Never raises: a failed call comes back with its error, to be retried on resume.
    """
    created, started = datetime.now(UTC), time.monotonic()
    try:
        response = client.chat.completions.create(
            model=settings.name,
            messages=[{"role": "system", "content": settings.system_prompt}, {"role": "user", "content": prompt.text}],
            max_tokens=prompt.max_tokens,
            temperature=settings.temperature,
            seed=settings.seed if settings.seed is not None else omit,
            extra_body=settings.extra_body(),
        )
        choice, usage = response.choices[0], response.usage
        provider_error = (choice.model_extra or {}).get("error")
        if choice.finish_reason == "error" and provider_error is None:
            provider_error = "Provider returned finish_reason=error"
        details = usage.completion_tokens_details if usage else None
        return Completion(
            task_id=prompt.task_id, condition=prompt.condition, created=created,
            text=choice.message.content or "", finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=(details.reasoning_tokens or 0) if details else 0,
            # OpenRouter's additions to the OpenAI response shape.
            cost=(usage.model_extra or {}).get("cost") if usage else None,
            provider=(response.model_extra or {}).get("provider"),
            seconds=time.monotonic() - started, error=str(provider_error) if provider_error is not None else None,
        )
    # The only catch-all: one failed call (network, rate limit, odd response) must not stop a run of thousands.
    except Exception as error:  # noqa: BLE001
        return Completion(
            task_id=prompt.task_id,
            condition=prompt.condition,
            created=created, text="",
            finish_reason=None,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            cost=None,
            provider=None,
            seconds=time.monotonic() - started,
            error=f"{type(error).__name__}: {error}"
        )


def run_concurrently[T, R](fn: Callable[[T], R], items: list[T], workers: int) -> Generator[R, None, None]:
    """
    fn on every item in a pool of threads, yielding results as they finish.

    For network calls only: threads share one interpreter, so CPU-bound work would not run in parallel.
    Leaving early (Ctrl+C) cancels the calls not yet started.
    """
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for future in as_completed([pool.submit(fn, item) for item in items]):
            yield future.result()
    finally:
        pool.shutdown(cancel_futures=True)
