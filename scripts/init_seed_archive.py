"""Turn the three saved seed evaluations into starting archive records."""

import json
from inspect import getsource
from pathlib import Path
from src.archive import load_archive, save_archive
from src.seeds import ChainOfThoughtAgent, SelfConsistencyAgent, SelfRefineAgent

# One archive holds all designs; each baseline result is a separate input file.
# Load existing records, or start with an empty list if the archive does not exist.
archive_path = Path("results/archive.json")
records = load_archive(archive_path)

result_paths = [
    Path("results/validation_groq_ChainOfThoughtAgent.json"),
    Path("results/validation_groq_SelfConsistencyAgent.json"),
    Path("results/validation_groq_SelfRefineAgent.json"),
]

rationales = {
    "ChainOfThoughtAgent": (
        "Step-by-step reasoning may improve math accuracy while using "
        "only one model call per question."
    ),
    "SelfConsistencyAgent": (
        "Several independent solutions vote on the final answer, so an "
        "error in one attempt may not determine the result."
    ),
    "SelfRefineAgent": (
        "A separate critique may catch mistakes in the first draft; the "
        "agent revises only when the critique asks it to."
    ),
}

seed_classes = {
    agent.__name__: agent
    for agent in (ChainOfThoughtAgent, SelfConsistencyAgent, SelfRefineAgent)
}

for result_path in result_paths:
    # A baseline result file contains one JSON object (a Python dict).
    result = json.loads(result_path.read_text(encoding="utf-8"))

    # Build one design-plus-evaluation record from this result.
    record = {
        "id": result['agent'],  # use a different stable ID for each seed
        "generation": 0,
        "kind": "seed",
        "code_source": "src/seeds.py",
        "code": getsource(seed_classes[result["agent"]]),
        "rationale": rationales[result["agent"]],
        "evaluations": [
            {
                "purpose": "smoke",
                "split": result["split"],
                "model": result["model"],
                "examples": result["examples"],
                "correct": result["correct"],
                "llm_calls": result["llm_calls"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "latency_seconds": result["latency_seconds"],
                "errors": result["errors"],
            }
        ],
    }

    # Preserve existing evaluations; backfill code for seeds created before
    # the archive stored source snapshots.
    existing = next((item for item in records if item["id"] == record["id"]), None)
    if existing is None:
        records.append(record)
    else:
        existing.setdefault("code", record["code"])

# Save the full updated list to the one archive file.
save_archive(archive_path, records)
