import pytest

from src.agents.demo import demo_answer
from src.metrics.accuracy import dataset_kind, extract_answer, score_answer

PROMPT = "You are a math solver.\n\nQuestion:\n{}\n\nPlease show all your work and reasoning, then state your final answer."


@pytest.mark.parametrize("question, expected", [
    ("What is 2 + 3?", "5"),
    ("What is 7 * 8?", "56"),
    ("What is (2 + 3) * 4?", "20"),
    ("What is 7 / 2?", "3.50"),
    ("What is 1 / 0?", "0"),
    ("A box holds 12 pens. How many pens are in 3 boxes?", "0"),
])
def test_demo_answer(question, expected):
    assert demo_answer(PROMPT.format(question))[0] == expected


def test_demo_answer_does_not_run_code():
    assert demo_answer(PROMPT.format("__import__('os').getcwd()"))[0] == "0"


@pytest.mark.parametrize("name, topic, kind", [
    ("data/scaling/superglue_sample.csv", "", "superglue"),
    ("x.csv", "superglue_boolq", "superglue"),
    ("mathbench", "", "mathbench"),
    ("data/toolqa.json", "", "toolqa"),
    ("gsm8k", "gsm8k", "numeric"),
])
def test_dataset_kind(name, topic, kind):
    assert dataset_kind(name, topic) == kind


@pytest.mark.parametrize("answer, reference, kind, expected", [
    ("Yes", "Yes", "superglue", 1),
    ("No", "Yes", "superglue", 0),
    ("the battery was dead.", "The battery was dead", "superglue", 1),
    (None, "Yes", "superglue", 0),
    ("x = 2 or x = 3", "x = 2 or x = 3", "mathbench", 1),
    ("x = 9 or x = 3", "x = 2 or x = 3", "mathbench", 0),
    ("4", "x = 4", "mathbench", 1),
    ("2x+3", "2x + 3", "mathbench", 1),
    ("$306.20", "306.2 USD", "toolqa", 1),
    ("8:00 PM", "8:00 PM", "toolqa", 1),
    ("9:00 PM", "8:00 PM", "toolqa", 0),
    ("1,000", "work #### 1000", "numeric", 1),
    ("12", "work #### 13", "numeric", 0),
])
def test_score_answer(answer, reference, kind, expected):
    assert score_answer(answer, reference, kind) == expected


@pytest.mark.parametrize("text, kind, expected", [
    ("There is no doubt.\nFinal Answer: Yes, it does.", "superglue", "Yes"),
    ("I say no at first. The answer is yes", "superglue", "Yes"),
    ("It failed, no power.\n**Final Answer:** The battery was dead.", "superglue", "The battery was dead"),
    ("Final Answer: x = 4", "mathbench", "x = 4"),
    ("so 3 + 4 = 7\n#### 7", "numeric", "7"),
])
def test_extract_answer(text, kind, expected):
    assert extract_answer(text, kind) == expected
