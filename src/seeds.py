"""Hand-designed starting agents for the ADAS search archive.

Each agent receives the same math question through ``forward(task)`` and
returns text with a final numeric answer. We evaluate these agents before
search so their code and scores become examples for the meta-agent.

The three baselines differ in their Python control flow:

* ChainOfThoughtAgent: ask the LLM to reason once, then return its answer.
* SelfConsistencyAgent: ask independently several times, extract the final
  numbers, and return the answer with the most votes.
* SelfRefineAgent: draft an answer, ask a critic to review it, and revise at
  most once if the critic does not approve it.

The LLM client handles individual model calls. These classes decide when to
call it and what context to pass. Each call is stateless, so later prompts
must explicitly include the question, draft, or feedback they need.
"""

from collections import Counter

from evals.grader import predicted_number

from .llm_client import LLMClient


# System prompts specify the role and behaviour for each model call.
MATH_COT_PROMPT = (
    "Solve the grade-school math problem step by step. "
    "End with a separate line beginning 'Final answer:' followed by "
    "only the numeric answer, with no units or extra commentary."
)

MATH_CRITIC_PROMPT = (
    "Review a proposed solution to a grade-school math problem. "
    "Put exactly 'VERDICT: PASS' or 'VERDICT: REVISE' on the first line. "
    "Then briefly explain your decision. You do not have the reference answer."
)


class ChainOfThoughtAgent:
    """One model call that asks for reasoning and a final numeric answer."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def forward(self, task: str) -> str:
        """Return the model's response for one math question."""
        response = self.llm.complete(
            system_prompt=MATH_COT_PROMPT,
            user_prompt=task,
            temperature=0.0,
        )
        return response.text


class SelfConsistencyAgent:
    """Ask for several independent solutions and vote on final answers."""

    def __init__(self, llm: LLMClient, samples: int = 3):
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.llm = llm
        self.samples = samples

    def forward(self, task: str) -> str:
        """Collect independent attempts and return the first top-voted answer."""
        attempts = [] # list of strings containing the response attempts
        for _ in range(self.samples): # perform self.samples number of calls
            response = self.llm.complete(
                system_prompt=MATH_COT_PROMPT,
                user_prompt=task,
                temperature=0.7,
            )
            attempts.append(response.text)

        numbers = [predicted_number(text) for text in attempts] # list of all the answers given
        valid = [number for number in numbers if number is not None] # filter out None answers
        if not valid: # if al are None then return the issue
            return "No valid final answer"
        counts = Counter(valid) # returns a dictionary with the count of each element in valid
        top_answer = counts.most_common(1)[0][0] # returns top 1, obtains the pair, selects first index

        # iterating over all the numbers - find the first match and return the corresponding response
        for i in range(len(numbers)):
            if numbers[i] == top_answer:
                return attempts[i]


class SelfRefineAgent:
    """Draft an answer, check it, and revise at most once."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def forward(self, task: str) -> str:
        """Return the first draft or one revised answer."""
        draft = self.llm.complete(
            system_prompt=MATH_COT_PROMPT, # specifies the role and behaviour
            user_prompt=task, # the question sent to this model call
            temperature=0.0,
        ).text

        critique_prompt = (
            f"Question:\n{task}\n\n"
            f"Draft:\n{draft}\n\n"
            "Check the arithmetic and reasoning in the draft."
        )
        critique = self.llm.complete(
            system_prompt=MATH_CRITIC_PROMPT,
            user_prompt=critique_prompt,
            temperature=0.0,
        ).text

        if "VERDICT: PASS" in critique:
            return draft

        revision_prompt = (
            f"Question:\n{task}\n\n"
            f"Previous answer:\n{draft}\n\n"
            f"Critique:\n{critique}\n\n"
            "Revise the answer using the critique. End with a separate 'Final answer:' line containing only the number."
        )
        revision = self.llm.complete(
            system_prompt=MATH_COT_PROMPT,
            user_prompt=revision_prompt,
            temperature=0.0,
        ).text
        return revision
