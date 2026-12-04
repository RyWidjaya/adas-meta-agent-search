# ADAS Meta-Agent Search

A small-scale reimplementation of Meta-Agent Search from Hu, Lu, and Clune, *Automated Design of Agentic Systems* (ICLR 2025).

## Research question

Does an automatically discovered agent workflow improve answer accuracy enough to justify its additional LLM calls?

## Current state

The GSM8K loader, numeric grader, OpenAI and Groq clients, three seed agents, baseline evaluator, and seed archive initializer are implemented. Their data flow has been checked with scripted mock responses and a live one-question Groq smoke run. The three smoke results can be saved in a local archive, but full baseline scores have not been collected yet. Candidate execution and meta-agent search remain skeletons.

## How the system fits together

ADAS has three conceptual parts: a **search space** of possible agent workflows, a **search algorithm** that proposes workflows, and an **evaluator** that measures them. In this implementation, a candidate workflow is a Python `forward(task)` function that can call an LLM through a shared interface.

![ADAS data flow with repository file names](docs/architecture_flow.svg)

The teal boxes show the evaluation and search loop. The run-agent box names both execution paths: `evals/run_baselines.py` for hand-written seeds and `src/candidate_runner.py` for generated code. The dashed arrow shows the LLM client also serving the design search. The editable diagram source is in `docs/architecture_flow.dot`.

The baseline agents in `src/seeds.py` are evaluated first and initialize the archive. On each iteration, `src/search.py` reads that archive and asks the meta-agent LLM to propose a new workflow. `src/candidate_runner.py` runs the proposal on fixed questions from `evals/datasets.py`; `evals/grader.py` compares its answers with the hidden references. The archive stores the candidate code, score, cost, and errors for future iterations. `src/llm_client.py` supplies model calls to both the meta-agent and solving agents.

The archive supplies examples and feedback in the meta-agent's prompt; it does not train the model's weights. The search space is broader than the archive: it consists of all agent workflows allowed by the `forward(task)` contract and available tools.

For a detailed walkthrough of the architecture and the distinction between these concepts, see [the architecture guide](docs/architecture_guide.pdf).

The diagram source is `docs/architecture_flow.dot`. Its SVG and PNG can be regenerated with Graphviz using `dot -Tsvg docs/architecture_flow.dot -o docs/architecture_flow.svg` and `dot -Tpng -Gdpi=160 docs/architecture_flow.dot -o docs/architecture_flow.png`.

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/llm_client.py` | One model-call interface and usage accounting for every agent. |
| `src/seeds.py` | Human-designed baseline workflows and archive starting points. |
| `src/archive.py` | Load and save the list of agent designs and evaluations. |
| `src/candidate_runner.py` | Run generated code with time and resource limits; capture errors. |
| `src/search.py` | Coordinate proposal, evaluation, and archive updates. |
| `evals/datasets.py` | Load fixed validation and held-out question samples. |
| `evals/grader.py` | Extract and compare numeric GSM8K answers. |
| `evals/run_baselines.py` | Run each baseline on the same questions and record per-question scores and model usage. |
| `scripts/init_seed_archive.py` | Combine saved seed results into the initial local archive. |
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

Create a virtual environment, install `requirements.txt`, and run Python from this repository's root. Create a local `.env` file with `GROQ_API_KEY` (and optionally `GROQ_MODEL`) or `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`). Keep `.env` out of Git. Choose the provider with `--provider`; results record the actual model ID, so comparisons should use the same model for every agent.

For a free live smoke run, [create your own Groq API key](https://console.groq.com/keys), put it after `GROQ_API_KEY=` in `.env`, and run `python -m evals.run_baselines --provider groq --examples 1`. Groq has a free tier with rate limits; this route uses its hosted OpenAI open-weight `openai/gpt-oss-20b` model, not OpenAI's paid API. Raise `--examples` only after the one-question run succeeds. To use OpenAI later, run `python -m evals.run_baselines --provider openai --examples 1` with an OpenAI account that has API credits. Live runs write per-agent JSON files under `results/`; the scripted mock is only for checking control flow and cannot produce benchmark scores.

After the three Groq seed result files exist, run `python -m scripts.init_seed_archive` to save their designs and provisional smoke evaluations to `results/archive.json`. The initializer reads saved results and makes no new model calls. Both the baseline result files and archive are local experiment artifacts ignored by Git.

## Reference

Shengran Hu, Cong Lu, and Jeff Clune. *Automated Design of Agentic Systems*. ICLR 2025. https://arxiv.org/abs/2408.08435
