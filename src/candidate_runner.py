"""Result record for one candidate run."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateResult:
    response: str | None
    error: str | None
    timed_out: bool
