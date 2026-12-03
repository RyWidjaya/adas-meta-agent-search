# ADAS Meta-Agent Search

A small-scale reimplementation of Meta-Agent Search from Hu, Lu, and Clune, *Automated Design of Agentic Systems* (ICLR 2025).

## Research question

Does an automatically discovered agent workflow improve answer accuracy enough to justify its additional LLM calls?

## Current state

The GSM8K dataset loader and numeric grading utilities are in place. The remaining modules are skeletons to be implemented during the project.

## How the system fits together

ADAS has three conceptual parts: a **search space** of possible agent workflows, a **search algorithm** that proposes workflows, and an **evaluator** that measures them. In this implementation, a candidate workflow is a Python `forward(task)` function that can call an LLM through a shared interface.

```mermaid
flowchart LR
    Seeds["src/seeds.py<br/>hand-written starting agents"] --> Archive["results/<br/>archive and task outcomes"]
    Archive --> Search["src/search.py<br/>propose next workflow"]
    Client["src/llm_client.py<br/>shared model calls and usage"] --> Search
    Search --> Runner["src/candidate_runner.py<br/>execute candidate with limits"]
    Data["evals/datasets.py<br/>fixed question samples"] --> Runner
    Client --> Runner
    Runner --> Grader["evals/grader.py<br/>compare with reference answers"]
    Data --> Grader
    Grader --> Archive
    Archive --> Analysis["analysis/<br/>accuracy, cost, and failures"]
```

The seeds initialize the archive. On each iteration, search reads that archive, requests a new candidate, evaluates it, and records the result. The archive supplies examples and feedback in the meta-agent's prompt; it does not train the model's weights.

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
