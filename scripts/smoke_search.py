"""Check the complete search loop locally without making API calls.

Run from the repository root with: python -m scripts.smoke_search
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.archive import load_archive
from src.llm_client import MockLLMClient
from src.search import run_search_iteration


def main() -> None:
    two_call_code = '''def forward(task):
    draft = llm.complete(system_prompt="Solve", user_prompt=task).text
    return llm.complete(system_prompt="Check", user_prompt=draft).text
'''
    one_call_code = '''def forward(task):
    return llm.complete(system_prompt="Solve", user_prompt=task).text
'''
    proposals = [
        json.dumps({"name": "TwoCall", "rationale": "Check a draft", "code": two_call_code}),
        json.dumps({"name": "OneCall", "rationale": "Answer directly", "code": one_call_code}),
        json.dumps({"name": "OneCall", "rationale": "A duplicate", "code": one_call_code}),
        "invalid JSON",
    ]
    meta_llm = MockLLMClient(proposals)
    solver_llm = MockLLMClient(["Draft: 4", "Final answer: 4", "Final answer: 4"])
    rows = [{"question": "What is 2 + 2?", "answer": "#### 4"}]

    with TemporaryDirectory() as directory:
        archive_path = Path(directory) / "archive.json"
        first_record = run_search_iteration(archive_path, meta_llm, rows, solver_llm, 10)
        first = load_archive(archive_path)
        assert first_record == first[0]
        assert len(first) == 1 and first[0]["generation"] == 1
        assert first[0]["evaluations"][0]["correct"] == 1
        assert first[0]["evaluations"][0]["llm_calls"] == 2

        run_search_iteration(archive_path, meta_llm, rows, solver_llm, 10)
        second = load_archive(archive_path)
        assert len(second) == 2 and second[1]["generation"] == 2
        assert second[1]["evaluations"][0]["llm_calls"] == 1

        try:
            run_search_iteration(archive_path, meta_llm, rows, solver_llm, 10)
        except ValueError as exc:
            assert "already contains" in str(exc)
        else:
            raise AssertionError("Duplicate name should fail")
        assert load_archive(archive_path) == second

        try:
            run_search_iteration(archive_path, meta_llm, rows, solver_llm, 10)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed proposal should fail")
        assert load_archive(archive_path) == second

    print("Search iterations, usage, archive updates, duplicate ID, and malformed proposal: passed")


if __name__ == "__main__":
    main()
