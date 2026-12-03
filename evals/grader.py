"""Turn GSM8K reference answers and agent responses into comparable numbers.

A dataset reference contains worked steps followed by ``#### 72``.
An agent response may contain reasoning, and is asked to include a separate
``Final answer: 72`` line. Only the evaluator sees the dataset reference;
the agent receives the question alone. We use Decimal to avoid float
rounding errors when comparing numeric strings.
"""

import re
from decimal import Decimal, InvalidOperation


# Match signed integers or decimals; commas are allowed in the number.
_NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
# (?i) ignores case; (?m) lets ^ and $ match individual response lines.
_FINAL_LINE = re.compile(rf"(?im)^\s*Final answer:\s*({_NUMBER})\s*$")


def reference_number(worked_answer: str) -> Decimal:
    """Read the final number after GSM8K's #### delimiter."""
    if "####" not in worked_answer:
        raise ValueError("GSM8K reference has no #### delimiter")
    # Split from the right so earlier worked steps cannot become the answer.
    raw = worked_answer.rsplit("####", 1)[1].strip().replace(",", "")
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid GSM8K reference answer: {raw!r}") from exc


def predicted_number(agent_response: str) -> Decimal | None:
    """Read a complete 'Final answer: NUMBER' line from agent output."""
    # If the model repeats the marker, use its last stated final answer.
    matches = list(_FINAL_LINE.finditer(agent_response))
    if not matches:
        return None
    return Decimal(matches[-1].group(1).replace(",", ""))


def grade_gsm8k(agent_response: str, worked_answer: str) -> bool:
    """Return whether a formatted agent response matches the reference."""
    prediction = predicted_number(agent_response)
    return prediction is not None and prediction == reference_number(worked_answer)
