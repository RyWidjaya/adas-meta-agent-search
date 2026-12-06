"""Evaluate a previously generated, manually reviewed proposal with Groq.

Example: python -m scripts.run_reviewed_proposal --proposal results/pending_live_proposal.json --reviewed
"""

import argparse
import json
from pathlib import Path

from evals.datasets import load_gsm8k_samples
from src.llm_client import GroqClient, MockLLMClient
from src.search import parse_proposal, run_search_iteration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("results/archive.json"))
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--reviewed", action="store_true", help="Confirm the generated Python was inspected before execution")
    args = parser.parse_args()

    if not args.reviewed:
        parser.error("Inspect the proposal's Python code first, then pass --reviewed")

    proposal = parse_proposal(args.proposal.read_text(encoding="utf-8"))
    validation_rows, _ = load_gsm8k_samples(validation_size=args.examples, test_size=1)

    # Replay the saved live meta-agent proposal. Only the solving calls below
    # go to Groq; this prevents generating a different, unreviewed candidate.
    replay_meta_llm = MockLLMClient([json.dumps(proposal)])
    record = run_search_iteration(
        args.archive,
        replay_meta_llm,
        validation_rows,
        GroqClient(reasoning_effort="low"),
        args.timeout_seconds,
    )
    evaluation = record["evaluations"][0]
    print(
        f"Saved {record['id']} (generation {record['generation']}): "
        f"{evaluation['correct']}/{evaluation['examples']} correct, "
        f"{evaluation['llm_calls']} solver calls, {evaluation['errors']} errors"
    )


if __name__ == "__main__":
    main()
