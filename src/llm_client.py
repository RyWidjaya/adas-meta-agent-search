"""One model-call interface shared by the meta-agent and solving agents."""

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI


_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


# @dataclass reduces need for __init__ when creating classes
@dataclass(frozen=True)
class LLMResponse:
    """
    One standard result for a model call, whichever provider made it.

    Agents read ``text`` to continue their workflow. The evaluator reads the
    other fields to measure cost and speed. ``@dataclass`` creates the usual
    initializer for these fields without a handwritten ``__init__``.
    ``frozen=True`` keeps a recorded result from being changed after the call.
    Token counts can be None if unavailable.
    """

    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_seconds: float
    model: str


# For documentation and static type checkers; this does not make an API call.
class LLMClient(Protocol):
    """Describe the method an agent expects from any LLM provider."""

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
        request_options = {}
        if getattr(self, "reasoning_effort", None) is not None:
            request_options["reasoning"] = {"effort": self.reasoning_effort}

        response = self._client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            store=False,
            **request_options,
        )

        elapsed = perf_counter() - started
        if response.status != "completed" or not response.output_text.strip():
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None)
            raise RuntimeError(f"Model returned no complete text (status={response.status}, reason={reason})")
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

    Agents still call the same ``complete`` method. An optional reasoning
    effort can control GPT-OSS output usage for live runs.
    """

    def __init__(self, model: str | None = None, reasoning_effort: str | None = None):
        if reasoning_effort not in (None, "low", "medium", "high"):
            raise ValueError("Groq reasoning_effort must be low, medium, or high")
        load_dotenv(_ENV_FILE)
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Set GROQ_API_KEY in .env to use the Groq provider")
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.reasoning_effort = reasoning_effort
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=45.0,
            max_retries=2,
        )


class AnthropicClient:
    """Adapt Anthropic's Messages API to the shared LLMClient interface.

    Current Claude models do not accept sampling temperature. The shared
    interface's default 0.0 means "no custom temperature" for this client;
    a nonzero value is rejected so an experiment cannot silently change.
    """

    def __init__(self, model: str | None = None):
        load_dotenv(_ENV_FILE)
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Set ANTHROPIC_API_KEY in .env to use AnthropicClient")
        self.model = model or os.getenv("ANTHROPIC_MODEL")
        if not self.model:
            raise ValueError("Set ANTHROPIC_MODEL in .env or pass model= to AnthropicClient")

        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError("Install the anthropic package to use AnthropicClient") from exc
        self._client = Anthropic(api_key=api_key, timeout=45.0, max_retries=2)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 800,
    ) -> LLMResponse:
        if temperature != 0.0:
            raise ValueError("AnthropicClient cannot honor a nonzero temperature; adjust the agent workflow")

        started = perf_counter()
        message = self._client.messages.create(
            model=self.model,
            max_tokens=max_output_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        elapsed = perf_counter() - started

        if message.stop_reason != "end_turn":
            raise RuntimeError(f"Anthropic response did not finish normally (stop_reason={message.stop_reason})")
        text = "".join(block.text for block in message.content if block.type == "text")
        if not text.strip():
            raise RuntimeError("Anthropic returned no text")

        usage = message.usage
        return LLMResponse(
            text=text,
            prompt_tokens=usage.input_tokens if usage else None,
            completion_tokens=usage.output_tokens if usage else None,
            latency_seconds=elapsed,
            model=message.model,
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
