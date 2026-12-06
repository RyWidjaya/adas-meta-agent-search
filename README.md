# ADAS Meta-Agent Search

A small-scale reimplementation of Meta-Agent Search from Hu, Lu, and Clune, *Automated Design of Agentic Systems* (ICLR 2025).

## Research question

Does an automatically discovered agent workflow improve answer accuracy enough to justify its additional LLM calls?

## Current state

The GSM8K loader, numeric grader, model clients, three seed agents, archive, candidate runner, and one-iteration meta-agent search loop are implemented. Mock checks cover candidate execution, two search iterations, usage recording, archive updates, and failed proposals. One reviewed generated design also completed a live three-question Groq smoke run; its local result is provisional. Full baseline comparisons, held-out evaluation, and analysis remain to be done.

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
| `src/llm_client.py` | One model-call interface with OpenAI, Groq, Anthropic, and mock clients. |
| `src/recording_client.py` | Record model calls, tokens, and latency during evaluation. |
| `src/seeds.py` | Human-designed baseline workflows and archive starting points. |
| `src/archive.py` | Load and save the list of agent designs and evaluations. |
| `src/candidate_runner.py` | Run generated code in a child process with a timeout and model-call limit; capture errors. |
| `src/search.py` | Coordinate proposal, evaluation, and archive updates. |
| `evals/datasets.py` | Load fixed validation and held-out question samples. |
| `evals/grader.py` | Extract and compare numeric GSM8K answers. |
| `evals/run_baselines.py` | Run each baseline on the same questions and record per-question scores and model usage. |
| `scripts/init_seed_archive.py` | Combine saved seed results into the initial local archive. |
| `scripts/generate_proposal.py` | Generate and save one proposal for code review. |
| `scripts/run_reviewed_proposal.py` | Evaluate a saved, reviewed proposal on validation rows. |
| `scripts/smoke_search.py` | Check the search loop locally with scripted mock responses. |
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

Create a virtual environment, install `requirements.txt`, and run Python from this repository's root. Create a local `.env` file with `GROQ_API_KEY` (and optionally `GROQ_MODEL`), `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`), or `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL`. Keep `.env` out of Git. The baseline command currently offers `--provider openai` and `--provider groq`; the live proposal scripts use Groq. Results record the actual model ID, so comparisons should use the same provider, model, and settings for every agent.

`AnthropicClient` implements the same interface for future runs. It requires an explicit `ANTHROPIC_MODEL` setting and has not been tested against a live Anthropic account. The adapter omits `temperature` for compatibility with current Claude API versions and raises on nonzero values rather than ignoring them. The existing SelfConsistency seed asks for `temperature=0.7`, so adapt its sampling strategy before evaluating it with Anthropic.

For a free live smoke run, [create your own Groq API key](https://console.groq.com/keys), put it after `GROQ_API_KEY=` in `.env`, and run `python -m evals.run_baselines --provider groq --examples 1`. Groq has a free tier with rate limits; this route uses its hosted OpenAI open-weight `openai/gpt-oss-20b` model, not OpenAI's paid API. Raise `--examples` only after the one-question run succeeds. To use OpenAI later, run `python -m evals.run_baselines --provider openai --examples 1` with an OpenAI account that has API credits. Live runs write per-agent JSON files under `results/`; the scripted mock is only for checking control flow and cannot produce benchmark scores.

After the three Groq seed result files exist, run `python -m scripts.init_seed_archive` to save their designs and provisional smoke evaluations to `results/archive.json`. The initializer reads saved results and makes no new model calls. Both the baseline result files and archive are local experiment artifacts ignored by Git.

To try one live search iteration, run `python -m scripts.generate_proposal`. It saves the meta-agent's proposed code under `results/`; inspect that Python before running it. Then run `python -m scripts.run_reviewed_proposal --proposal results/pending_live_proposal.json --reviewed --examples 3`. This replays the saved proposal through the search loop and uses Groq for the solving calls. The child process limits time and model calls but is **not a secure sandbox** for arbitrary Python. These small runs only check the pipeline; compare designs later on the same questions and model settings before drawing conclusions.

## Reference

Shengran Hu, Cong Lu, and Jeff Clune. *Automated Design of Agentic Systems*. ICLR 2025. https://arxiv.org/abs/2408.08435
