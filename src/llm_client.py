"""One model-call interface shared by the meta-agent and solving agents."""

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI


_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class LLMResponse:
    """One standard result for a model call, whichever provider made it.

    Agents read ``text`` to continue their workflow. The evaluator reads the
    other fields to measure cost and speed. ``@dataclass`` creates the usual
    initializer for these fields; ``frozen=True`` keeps a recorded result from
    being changed after the call. Token counts can be None if unavailable.
    """

    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_seconds: float
    model: str


class LLMClient(Protocol):
    """Describe the method an agent expects from any LLM provider.

    This is an interface, not an API call or an agent. A class can be used as
    an LLMClient if it has a compatible ``complete`` method; it does not need
    to inherit from this Protocol. That lets seeds and search use OpenAI,
    Groq, or a mock without changing their own code.
    """

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 800,
    ) -> LLMResponse:
        """Make one model call and return its text and measured usage."""
        ...


class OpenAIClient:
    """Concrete LLMClient that sends one request to OpenAI's Responses API.

    This class handles connection details and turns the SDK response into our
    common LLMResponse. The agent's role and behaviour come from the prompts
    passed to ``complete``, not from this client class.
    """

    def __init__(self, model: str | None = None):
        # Load local credentials/settings, then create the provider SDK object.
        load_dotenv(_ENV_FILE)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._client = OpenAI(timeout=45.0, max_retries=2)

    def complete(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0, max_output_tokens: int = 800,) -> LLMResponse:
        # Measure the whole request so evaluation can compare latency.
        started = perf_counter()
        response = self._client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            store=False,
        )
        elapsed = perf_counter() - started
        if response.status != "completed" or not response.output_text.strip():
            raise RuntimeError(f"Model returned no complete text (status={response.status})")
        usage = response.usage
        # Normalize provider-specific output into the same shape every agent sees.
        return LLMResponse(
            text=response.output_text,
            prompt_tokens=usage.input_tokens if usage else None,
            completion_tokens=usage.output_tokens if usage else None,
            latency_seconds=elapsed,
            model=response.model,
        )


class GroqClient(OpenAIClient):
    """Use Groq's free tier through its OpenAI-compatible Responses API.

    Only connection settings differ; the agents still call the same
    ``complete`` method and the evaluator records the actual model ID.
    """

    def __init__(self, model: str | None = None):
        load_dotenv(_ENV_FILE)
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Set GROQ_API_KEY in .env to use the Groq provider")
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=45.0,
            max_retries=2,
        )


class MockLLMClient:
    """Return scripted text for local workflow checks; never use for benchmark scores."""

    def __init__(self, responses: list[str]):
        self._responses = iter(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 800,
    ) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        try:
            text = next(self._responses)
        except StopIteration as exc:
            raise RuntimeError("No scripted mock response remains") from exc
        return LLMResponse(
            text=text,
            prompt_tokens=None,
            completion_tokens=None,
            latency_seconds=0.0,
            model="mock",
        )
