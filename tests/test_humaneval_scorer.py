import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.data.humaneval_loader import load_humaneval_dataset
from src.eval.code_executor import check_code_safety, execute_code_safely
from src.eval.humaneval_scorer import score_humaneval_candidate
from src.eval.solution_extractor import extract_solution

FORMATS = {
    "whole function in a code block": lambda t: f"Plan first.\n```python\n{t['prompt']}{t['canonical_solution']}\n```\nDone.",
    "body only": lambda t: t["canonical_solution"].strip(),
    "stub": lambda t: t["prompt"],
}


@pytest.mark.parametrize("name, passing", [("whole function in a code block", 164), ("body only", 164), ("stub", 0)])
def test_reference_solutions_pass_and_stubs_fail(name, passing):
    with open("data/humaneval/HumanEval.jsonl") as f:
        raw = {t["task_id"]: t for t in map(json.loads, f)}
    tasks = load_humaneval_dataset()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda t: score_humaneval_candidate(t, FORMATS[name](raw[t["qid"]]), False), tasks))
    assert len(results) == 164
    assert sum(r["passed"] for r in results) == passing


KEPT = '''Here is my solution.

```python
import math, os
from typing import List

LIMIT = 10
TABLE = {}
TABLE["a"] = 1

@staticmethod
def unused():
    return os.getcwd()

def helper(x):

    return math.sqrt(x) + LIMIT

def solve(
    xs: List[int],
) -> float:
    def inner(x):
        return helper(x) + TABLE["a"]

    # a comment
    return sum(inner(x) for x in xs)

print(solve([1]))
assert solve([]) == 1
if __name__ == "__main__":
    solve([2])
```

It works.'''


def test_helpers_imports_and_nested_functions_are_kept():
    code = extract_solution(KEPT, "solve")
    scope = {}
    exec(code, scope)  # would raise on the failing assert
    assert scope["solve"]([4]) == 13
    assert "# a comment" in code
    assert "getcwd" not in code and "print" not in code and "__main__" not in code


@pytest.mark.parametrize("response, value", [
    ("def f():\n    return 1\n\nThis is the answer.", 1),
    ("```python\ndef f():\n    return 1\n```\nBetter:\n```python\ndef f():\n    return 2\n```", 2),
    ("```python\ndef g():\n    return 3\n```\nand\n```python\ndef f():\n    return g()\n```", 3),
    ("1. Code:\n   ```python\n   def f():\n       return 4\n   ```", 4),
    ("```python\ndef f():\n    return 5\n", 5),  # the closing fence is missing
    ("f = lambda: 6", 6),
    ("```python\nreturn 7\n```", 7),
    ("x = 8\n    return x", 8),
])
def test_response_formats(response, value):
    scope = {}
    exec(extract_solution(response, "f", 'def f():\n    """Doc."""\n'), scope)
    assert scope["f"]() == value


@pytest.mark.parametrize("response", [
    "", "I cannot solve this.", "Sorry", "0", "def g():\n    return 1", "```python\ndef f():\n    return (1 +",
    "from solutions import f",
])
def test_no_solution(response):
    assert extract_solution(response, "f", 'def f():\n    """Doc."""\n') is None


@pytest.mark.parametrize("code, safe", [
    ("from math import cos", True),
    ("import re\nre.compile('a')", True),
    ("def f(files):\n    return retrieval(files)", True),
    ("import os.path", False),
    ("from subprocess import run", False),
    ("open('x')", False),
    ("import builtins", False),
    ("pd.eval('1')", False),
    ("exec('1')", False),
])
def test_safety_check(code, safe):
    assert check_code_safety(code) is safe


@pytest.mark.parametrize("expression, passed", [("2 + 3 * 4 // 5", True), ("__import__('os').getpid()", False)])
def test_eval_only_calculates(expression, passed):
    code = f"def f():\n    return eval({expression!r})"
    result = execute_code_safely(code, "def check(f):\n    assert f() is not None\n", "f")
    assert result["passed"] is passed
