"""Result record for one candidate run."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateResult:
    response: str | None
    error: str | None
    timed_out: bool


class _WorkerLLM:
    def __init__(self, connection):
        self.connection = connection

    def complete(self, system_prompt, user_prompt, *, temperature=0.0, max_output_tokens=800,):

        request = {
            "type": "llm_request",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }

        self.connection.send(request)
        response = self.connection.recv()
        return response
