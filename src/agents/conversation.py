"""What is sent to a model: the question, its earlier answers and the coaching.

Every provider uses these functions, so that a second turn always shows the model
the answer it is asked to correct, and all models may write equally long answers.
"""
import os
from typing import Any, Dict, List

from src.rts.instructions import instruction_text

# Used when an earlier answer is sent without a coaching template.
DEFAULT_FOLLOW_UP = "Review your previous answer, then give your final answer."

# The same limit for every provider: a model that is cut off earlier than another
# scores worse for a reason that has nothing to do with the model.
MAX_OUTPUT_TOKENS = 2048


def max_output_tokens(provider: str) -> int:
    """Longest answer to ask for; <PROVIDER>_MAX_TOKENS overrides the default."""
    return int(os.getenv(f"{provider.upper()}_MAX_TOKENS") or MAX_OUTPUT_TOKENS)


def build_messages(q: str, hist: List[Dict[str, Any]] | None, template: str | None) -> List[Dict[str, str]]:
    """Return alternating user and assistant messages, ending with a user message.

    hist holds the earlier turns as the runner records them. Only the response and the
    coaching that led to it are sent, never the score or the test results.
    template is coaching text for the new turn.
    """
    if not hist:
        return [{"role": "user", "content": f"{q}\n[Instruction]: {template}" if template else q}]
    messages = [{"role": "user", "content": q}]
    for number, turn in enumerate(hist):
        if number:
            earlier = turn.get("template")
            messages.append({"role": "user", "content": instruction_text(earlier) if earlier else DEFAULT_FOLLOW_UP})
        messages.append({"role": "assistant", "content": turn["response_text"]})
    messages.append({"role": "user", "content": template or DEFAULT_FOLLOW_UP})
    return messages


def as_transcript(messages: List[Dict[str, str]]) -> str:
    """Flatten messages for providers that take a single prompt string."""
    if len(messages) == 1:
        return messages[0]["content"]
    names = {"user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{names[m['role']]}: {m['content']}" for m in messages) + "\n\nAssistant:"
