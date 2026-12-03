"""Extract and compare numeric GSM8K answers."""

import re
from decimal import Decimal, InvalidOperation


_NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
_FINAL_LINE = re.compile(rf"(?im)^\s*Final answer:\s*({_NUMBER})\s*$")


def reference_number(worked_answer: str) -> Decimal:
    """Read the final number after GSM8K's #### delimiter."""
    if "####" not in worked_answer:
        raise ValueError("GSM8K reference has no #### delimiter")
    raw = worked_answer.rsplit("####", 1)[1].strip().replace(",", "")
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid GSM8K reference answer: {raw!r}") from exc


def predicted_number(agent_response: str) -> Decimal | None:
    """Read a complete 'Final answer: NUMBER' line from agent output."""
    matches = list(_FINAL_LINE.finditer(agent_response))
    if not matches:
        return None
    return Decimal(matches[-1].group(1).replace(",", ""))


def grade_gsm8k(agent_response: str, worked_answer: str) -> bool:
    """Return whether a formatted agent response matches the reference."""
    prediction = predicted_number(agent_response)
    return prediction is not None and prediction == reference_number(worked_answer)
