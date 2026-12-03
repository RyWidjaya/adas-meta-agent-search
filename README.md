# ADAS Meta-Agent Search

A small-scale reimplementation of Meta-Agent Search from Hu, Lu, and Clune, *Automated Design of Agentic Systems* (ICLR 2025).

## Research question

Does an automatically discovered agent workflow improve answer accuracy enough to justify its additional LLM calls?

## Current state

The GSM8K dataset loader and numeric grading utilities are in place. Agent baselines, candidate execution, search, and experiments are next.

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
