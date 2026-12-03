# ADAS Meta-Agent Search

A small-scale reimplementation of Meta-Agent Search from Hu, Lu, and Clune, *Automated Design of Agentic Systems* (ICLR 2025).

## Research question

Does an automatically discovered agent workflow improve answer accuracy enough to justify its additional LLM calls?

## Current state

The GSM8K dataset loader and numeric grading utilities are in place. The remaining modules are skeletons to be implemented during the project.

## How the system fits together

ADAS has three conceptual parts: a **search space** of possible agent workflows, a **search algorithm** that proposes workflows, and an **evaluator** that measures them. In this implementation, a candidate workflow is a Python `forward(task)` function that can call an LLM through a shared interface.

```mermaid
flowchart TD
    Seeds["Baseline agents"] --> Archive["Archive: designs and results"]
    Archive --> Search["Meta-agent proposes code"]
    Search --> Runner["Sandbox runs candidate"]
    Runner --> Grader["Grade answers and record cost"]
    Grader --> Archive
    Archive --> Analysis["Analyse results"]
```

The baseline agents in `src/seeds.py` are evaluated first and initialize the archive. On each iteration, `src/search.py` reads that archive and asks the meta-agent LLM to propose a new workflow. `src/candidate_runner.py` runs the proposal on fixed questions from `evals/datasets.py`; `evals/grader.py` compares its answers with the hidden references. The archive stores the candidate code, score, cost, and errors for future iterations. `src/llm_client.py` supplies model calls to both the meta-agent and solving agents.

The archive supplies examples and feedback in the meta-agent's prompt; it does not train the model's weights. The search space is broader than the archive: it consists of all agent workflows allowed by the `forward(task)` contract and available tools.

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/llm_client.py` | One model-call interface and usage accounting for every agent. |
| `src/seeds.py` | Human-designed baseline workflows and archive starting points. |
| `src/candidate_runner.py` | Run generated code with time and resource limits; capture errors. |
| `src/search.py` | Coordinate proposal, evaluation, and archive updates. |
| `evals/datasets.py` | Load fixed validation and held-out question samples. |
| `evals/grader.py` | Extract and compare numeric GSM8K answers. |
| `results/` | Saved candidates, per-question outcomes, and metrics. |
| `analysis/` | Scripts or notebooks that read saved results. |

## Experiment plan

- Search on a fixed validation sample from the GSM8K training split.
- Select an agent using validation results only.
- Compare it with hand-written baselines on held-out GSM8K test questions.
- Record correctness, LLM calls, token usage, latency, and failures.
- Evaluate transfer to MBPP if the code-task interface and grader are ready.

This is a small-scale study of the ADAS method, not a reproduction of the paper's reported scores or datasets.

## Setup

Create a virtual environment, install `requirements.txt`, and run Python from this repository's root.

## Reference

Shengran Hu, Cong Lu, and Jeff Clune. *Automated Design of Agentic Systems*. ICLR 2025. https://arxiv.org/abs/2408.08435
