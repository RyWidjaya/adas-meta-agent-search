"""Evaluate any seed agent on fixed GSM8K rows and record each outcome."""

import argparse
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from openai import APIError

from src.llm_client import LLMClient, LLMResponse

from .grader import grade_gsm8k, predicted_number


class RecordingClient:
    """Forward model calls while keeping their usage records for evaluation."""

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


def _sum_tokens(calls: list[LLMResponse], field: str) -> int | None:
    """Keep missing token reports distinct from a measured zero."""
    values = [getattr(call, field) for call in calls]
    return sum(values) if all(value is not None for value in values) else None


def evaluate_agent(
    agent_factory: Callable[[LLMClient], Any],
    rows: Iterable[Mapping[str, str]],
    client: LLMClient,
    *,
    split_name: str,
) -> dict[str, Any]:
    """Run one agent on each row, capturing scores, errors, and call usage.

    Give the agent only row['question']; row['answer'] stays in this evaluator.
    The returned per-question records are for analysis, not the meta-agent prompt.
    """
    recording_client = RecordingClient(client)
    agent = agent_factory(recording_client)
    outcomes = []

    for index, row in enumerate(rows):
        start = len(recording_client.responses)
        try:
            response_text = agent.forward(row["question"])
            correct = grade_gsm8k(response_text, row["answer"])
            prediction = predicted_number(response_text)
            error = None
        except APIError:
            # A provider failure invalidates the experiment, not the agent.
            raise
        except Exception as exc:
            response_text = ""
            correct = False
            prediction = None
            error = f"{type(exc).__name__}: {exc}"

        calls = recording_client.responses[start:]
        outcomes.append({
            "id": f"{split_name}:{index}",
            "question": row["question"],
            "response": response_text,
            "prediction": str(prediction) if prediction is not None else None,
            "correct": correct,
            "error": error,
            "llm_calls": len(calls),
            "prompt_tokens": _sum_tokens(calls, "prompt_tokens"),
            "completion_tokens": _sum_tokens(calls, "completion_tokens"),
            "latency_seconds": sum(call.latency_seconds for call in calls),
        })

    return {
        "agent": type(agent).__name__,
        "split": split_name,
        "model": recording_client.responses[0].model if recording_client.responses else None,
        "examples": len(outcomes),
        "correct": sum(item["correct"] for item in outcomes),
        "accuracy": sum(item["correct"] for item in outcomes) / len(outcomes) if outcomes else None,
        "errors": sum(item["error"] is not None for item in outcomes),
        "llm_calls": sum(item["llm_calls"] for item in outcomes),
        "prompt_tokens": _sum_tokens(recording_client.responses, "prompt_tokens"),
        "completion_tokens": _sum_tokens(recording_client.responses, "completion_tokens"),
        "latency_seconds": sum(call.latency_seconds for call in recording_client.responses),
        "outcomes": outcomes,
    }


def save_live_result(result: dict[str, Any], path: Path) -> None:
    """Save real evaluation data; never present scripted mock scores as results."""
    if result["model"] in (None, "mock"):
        raise ValueError("Only live model evaluations can be saved as results")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    """Run all three baselines on a small, fixed GSM8K validation sample."""
    from evals.datasets import load_gsm8k_samples
    from src.llm_client import GroqClient, OpenAIClient
    from src.seeds import ChainOfThoughtAgent, SelfConsistencyAgent, SelfRefineAgent

    parser = argparse.ArgumentParser(description="Run live GSM8K seed baselines")
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--provider", choices=("openai", "groq"), default="openai")
    args = parser.parse_args()

    client_class = GroqClient if args.provider == "groq" else OpenAIClient
    validation, _ = load_gsm8k_samples(validation_size=args.examples, test_size=1)
    for agent_class in (ChainOfThoughtAgent, SelfConsistencyAgent, SelfRefineAgent):
        result = evaluate_agent(
            agent_class, validation, client_class(), split_name="validation"
        )
        path = Path("results") / f"validation_{args.provider}_{agent_class.__name__}.json"
        save_live_result(result, path)
        print(f"{agent_class.__name__}: {result['correct']}/{result['examples']} correct; "
              f"{result['llm_calls']} model calls; saved to {path}")


if __name__ == "__main__":
    main()
