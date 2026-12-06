"""Check the candidate runner locally without making API calls.

Run from the repository root with: python -m scripts.smoke_candidate_runner
"""

from src.candidate_runner import run_candidate
from src.llm_client import MockLLMClient
from textwrap import dedent


def main() -> None:
    # Two model calls prove the parent keeps answering requests until forward
    # returns one final answer. The mock replies in the order listed here.
    client = MockLLMClient(["Draft: 4", "Final answer: 4"])
    code = dedent(r"""
            def forward(task):
                draft = llm.complete(system_prompt="Solve", user_prompt=task).text
                final = llm.complete(
                    system_prompt="Check the draft",
                    user_prompt=f"Question: {task}\nDraft: {draft}",
                ).text
                return final
            """)
    result = run_candidate(code, "What is 2 + 2?", client, timeout_seconds=10)
    assert result.response == "Final answer: 4" and result.error is None, result
    assert len(client.calls) == 2
    print("Two LLM requests and final answer: passed")

    # The third request must be refused before the mock client receives it.
    limited_client = MockLLMClient(["first", "second", "third"])
    limited_code = dedent("""
            def forward(task):
                for _ in range(3):
                    llm.complete(system_prompt="Solve", user_prompt=task)
                return "Final answer: 4"
            """)
    limited = run_candidate(
        limited_code, "What is 2 + 2?", limited_client,
        timeout_seconds=10, max_llm_calls=2,
    )
    assert limited.error == "model-call limit exceeded", limited
    assert len(limited_client.calls) == 2
    print("Model-call limit: passed")

    invalid = run_candidate("def forward(:", "task", MockLLMClient([]), 10)
    assert invalid.response is None and "SyntaxError" in invalid.error
    print("Invalid candidate code: passed")

    timeout = run_candidate(
        "def forward(task):\n    while True: pass",
        "task",
        MockLLMClient([]),
        timeout_seconds=0.5,
    )
    assert timeout.timed_out and timeout.response is None
    print("Candidate timeout: passed")


if __name__ == "__main__":
    # Required on Windows: spawned children import this module, so the checks
    # must run only in the original parent process.
    main()
