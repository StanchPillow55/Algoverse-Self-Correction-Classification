"""Offline stand-in for a model, used when DEMO_MODE=1 or provider="demo".

It solves plain arithmetic ("What is 7 * 8?") and answers "0" to everything
else, so demo accuracy says nothing about any real model.
"""
import ast
import operator
import re
from typing import Tuple

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_EXPRESSION = re.compile(r"[-(\s]*\d[\d.\s()+\-*/]*")


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError("not plain arithmetic")


def question_text(prompt: str) -> str:
    """Return only the question from a runner prompt.

    The runner puts the question after "Question:" and adds instructions after
    a blank line. Those instructions contain punctuation that is not part of
    the expression.
    """
    text = prompt.split("Question:\n", 1)[-1]
    for marker in ("\n\nPlease show", "Output format:"):
        text = text.split(marker, 1)[0]
    return text


def demo_answer(prompt: str) -> Tuple[str, float, str]:
    """Return (answer, confidence, response text)."""
    candidates = [m.group(0).strip().rstrip(".").strip() for m in _EXPRESSION.finditer(question_text(prompt))]
    for expression in sorted(candidates, key=len, reverse=True):
        try:
            tree = ast.parse(expression, mode="eval")
            if not isinstance(tree.body, ast.BinOp):
                continue
            value = _evaluate(tree)
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        answer = str(int(value)) if float(value).is_integer() else f"{value:.2f}"
        text = (
            f"Let me solve this step by step.\n\nCalculating: {expression}\n"
            f"Result: {answer}\n\nTherefore, the answer is {answer}."
        )
        return answer, 0.95, text
    return "0", 0.3, "I cannot solve this problem. The answer is 0."
