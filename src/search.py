"""Meta-agent proposal, evaluation, and archive update loop.
"""

import json
from textwrap import dedent
from .candidate_runner import run_candidate
from evals.grader import grade_gsm8k
from .archive import load_archive, save_archive
from .recording_client import RecordingClient, sum_tokens

# search.py is the coordinator
# for one iteration ask the meta-agent for a design, run that design on validation questions, grade it, then update the archive

def parse_proposal(text):
    text_dict = json.loads(text)

    # confirms the returned object is a dict
    if not isinstance(text_dict, dict):
        raise ValueError("Must return a dictionary")

    name = text_dict.get("name")
    rationale = text_dict.get("rationale")
    code = text_dict.get("code")

    # confirm the fields are all strings and non-empty
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Must store a non-empty string")

    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Must store a non-empty string")

    if not isinstance(code, str) or not code.strip():
        raise ValueError("Must store a non-empty string")

    return text_dict


# Prompt for the meta-agent describing its role
# Explains the required context that it requires to generate new architectures
META_SYSTEM_PROMPT = (
    # Role and objective
    "You are a meta-agent designing reusable Python workflows for GSM8K math questions. "
    "Use the archive supplied in the user prompt to propose one meaningful new design. "
    "Consider both answer accuracy and the number of model calls. "

    # Execution contract - what forward(task) must do and how it can call llm
    # Specifically explains the workflow/process involved in retrieving a response from an agent/llm
    "The proposed code must define a top-level function forward(task). "
    "The task argument is one question string; forward must return one answer string "
    "ending with a separate line formatted as Final answer: NUMBER. "
    "Inside forward, the provided llm object supports "
    "llm.complete(system_prompt=..., user_prompt=..., temperature=..., max_output_tokens=...). "
    "Each call returns an object whose .text field contains the model's reply. "
    "Do not create an API client or access files, environment variables, or the network. "

    # Output contract - states what should be returned and the required JSON fields
    "Return only one valid JSON object with three non-empty string fields: "
    "name (a short architecture name), rationale (what the workflow does and why), "
    "and code (complete Python source defining forward). "
    "Do not include Markdown fences or any text outside the JSON object."
)

# pass in records - list of dict representing design-plus-evaluations records
def build_proposal_prompt(records):
    formatted_records = []

    for record in records:
        evaluation = record["evaluations"][-1]
        formatted = dedent(f"""\
            id: {record['id']}
            generation: {record['generation']}
            kind: {record['kind']}
            rationale: {record['rationale']}
            evaluation:
              purpose: {evaluation['purpose']}
              model: {evaluation['model']}
              correct: {evaluation['correct']} / {evaluation['examples']}
              llm_calls: {evaluation['llm_calls']}
              prompt_tokens: {evaluation['prompt_tokens']}
              completion_tokens: {evaluation['completion_tokens']}
              errors: {evaluation['errors']}
            """).strip()

        # Every record carries a code snapshot. Seed code is class-based;
        # generated code uses the forward(task) interface.
        if isinstance(record.get("code"), str) and record["code"].strip():
            code_label = "seed class source (adapt to forward(task))" if record["kind"] == "seed" else "candidate code"
            formatted += f"\n{code_label}:\n```python\n{record['code']}\n```"

        formatted_records.append(formatted)

    archive_text = "\n\n---\n\n".join(formatted_records) if formatted_records else "No previous designs."
    user_prompt = f"""Here are the previous agent designs and their evaluations.
Seed scores are one-question smoke checks, so treat them as provisional.
Seed records show class-based implementations using self.llm; adapt their ideas
to the required top-level forward(task) function using the supplied llm object.

{archive_text}

Propose one meaningfully different workflow for GSM8K."""

    return user_prompt


# Asks the meta-agent to generate a new architecture
def propose_candidate(records, meta_llm):
    user_prompt = build_proposal_prompt(records)

    # meta_llm is an already-created LLM client object passed into propose_candidate
    # makes the api call and retrieves the generated architecture response
    llm_output = meta_llm.complete(
        system_prompt=META_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_output_tokens=5000,
    )

    # parses the generated architecture to structure json
    proposal_dict = parse_proposal(llm_output.text)

    # returns the structured json response
    return proposal_dict


# Run the workflow and grade it on examples - return a summary dict of outcomes as well as details of the run results
def evaluate_candidate(proposal, rows, solver_llm, timeout_seconds):
    # Use the same proposed workflow for every validation question.
    code = proposal["code"]
    outcomes = [] # graded evaluations list
    recording_llm = RecordingClient(solver_llm)

    for row in rows:
        # Only the question goes to the candidate; the answer stays with the grader.
        result = run_candidate(code, row["question"], recording_llm, timeout_seconds)

        # A failed or timed-out run has no answer to grade.
        correct = (
            grade_gsm8k(result.response, row["answer"])
            if result.response is not None and result.error is None and not result.timed_out
            else False
        )
        outcomes.append({
            "response": result.response,
            "correct": correct,
            "error": result.error,
            "timed_out": result.timed_out,
        })

    # Summarize the whole validation run, not just the final question.
    # Give the llm important context such as purpose and split to help it understand the task
    return {
        "purpose": "validation",
        "split": "validation",
        "model": recording_llm.responses[0].model if recording_llm.responses else getattr(solver_llm, "model", None),
        "reasoning_effort": getattr(solver_llm, "reasoning_effort", None),
        "examples": len(outcomes),
        "correct": sum(item["correct"] for item in outcomes),
        "llm_calls": len(recording_llm.responses),
        "prompt_tokens": sum_tokens(recording_llm.responses, "prompt_tokens"),
        "completion_tokens": sum_tokens(recording_llm.responses, "completion_tokens"),
        "latency_seconds": sum(call.latency_seconds for call in recording_llm.responses),
        "errors": sum(item["error"] is not None or item["timed_out"] for item in outcomes),
        "outcomes": outcomes,
    }


def run_search_iteration(archive_path, meta_llm, rows, solver_llm, timeout_seconds):
    # Load the archive JSON into a list of design records.
    # Add the new design after it has been evaluated.
    records = load_archive(archive_path)

    # retrieve the generated architecture from the llm
    proposal = propose_candidate(records, meta_llm)

    # A repeated name would make two archive records share the same ID.
    if any(record["id"] == proposal["name"] for record in records):
        raise ValueError(f"Archive already contains a design named {proposal['name']!r}")

    # evaluate the proposed architecture
    proposal_evaluation = evaluate_candidate(proposal, rows, solver_llm, timeout_seconds)

    # evaluated record to be added to the list of records
    new_record = {
        "id": proposal["name"],
        "generation": max((record["generation"] for record in records), default=0) + 1,
        "kind": "generated",
        "rationale": proposal["rationale"],
        "code": proposal["code"], # store generated source for future proposals
        "evaluations": [proposal_evaluation],
    }

    # append new record to our list of record dicts
    records.append(new_record)

    # save the new archive with the new record appended
    save_archive(archive_path, records)
    return new_record
