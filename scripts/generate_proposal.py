"""Ask Groq for one new design and save it for code review.

Run from the repository root with: python -m scripts.generate_proposal
"""

import argparse
import json
from pathlib import Path

from src.archive import load_archive
from src.llm_client import GroqClient
from src.recording_client import RecordingClient
from src.search import propose_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/archive.json"))
    parser.add_argument("--output", type=Path, default=Path("results/pending_live_proposal.json"))
    args = parser.parse_args()

    records = load_archive(args.archive)
    meta_llm = RecordingClient(GroqClient(reasoning_effort="low"))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    try:
        proposal = propose_candidate(records, meta_llm)
    finally:
        # Keep the raw response for debugging even if strict JSON parsing fails.
        if meta_llm.responses:
            args.output.with_suffix(".raw.txt").write_text(
                meta_llm.responses[0].text, encoding="utf-8"
            )

    args.output.write_text(json.dumps(proposal, indent=2), encoding="utf-8")
    response = meta_llm.responses[0]
    usage_path = args.output.with_suffix(".usage.json")
    usage_path.write_text(json.dumps({
        "model": response.model,
        "reasoning_effort": "low",
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "latency_seconds": response.latency_seconds,
    }, indent=2), encoding="utf-8")
    print(f"Saved {proposal['name']} to {args.output}; inspect its code before running it")


if __name__ == "__main__":
    main()
