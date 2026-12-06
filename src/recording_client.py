"""Record model responses while forwarding calls to a real or mock client."""

from .llm_client import LLMClient, LLMResponse


class RecordingClient:
    """Behave like the wrapped client and retain each returned LLMResponse."""

    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.responses: list[LLMResponse] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 800,
    ) -> LLMResponse:
        response = self.inner.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        self.responses.append(response)
        return response


def sum_tokens(calls: list[LLMResponse], field: str) -> int | None:
    """Return None when the provider did not report every call's token count."""
    values = [getattr(call, field) for call in calls]
    return sum(values) if all(value is not None for value in values) else None
