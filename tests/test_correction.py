"""A second turn shows the model its own answer and does not reveal the answer key."""
import sys
from types import SimpleNamespace as NS

import pytest

from src.agents.conversation import MAX_OUTPUT_TOKENS, as_transcript, build_messages
from src.agents.learner import LearnerBot
from src.ensemble.learner import EnsembleLearnerBot
from src.loop.runner import run_dataset
from src.rts.instructions import instruction_text
from tests.test_loop import write_csv

TURNS = [
    {"response_text": "FIRST TRY 4", "answer": "4", "template": None, "accuracy": 0, "teacher_bias": "SECRET"},
    {"response_text": "SECOND TRY 6", "answer": "6", "template": "devils_advocate_v1", "accuracy": 0,
     "execution_details": {"error": "SECRET"}},
]
EXPECTED = [
    ("user", "What is 2 + 3?"),
    ("assistant", "FIRST TRY 4"),
    ("user", instruction_text("devils_advocate_v1")),
    ("assistant", "SECOND TRY 6"),
    ("user", instruction_text("try_again_concise")),
]


def pairs(messages):
    return [(m["role"], m["content"]) for m in messages if m["role"] != "system"]


@pytest.fixture
def sent(monkeypatch):
    """Replace every provider library; keep what would have been sent."""
    log = {}

    def chat(**kwargs):
        log.update(kwargs)
        return NS(choices=[NS(message=NS(content="ok"))], usage=None)

    def message(**kwargs):
        log.update(kwargs)
        return NS(content=[NS(text="ok")], usage=None)

    def replicate_run(model, input):
        log.update(input)
        return ["o", "k"]

    client = NS(chat=NS(completions=NS(create=chat)))
    monkeypatch.setenv("TOGETHER_API_KEY", "test")
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **_: client))
    monkeypatch.setitem(sys.modules, "together", NS(Together=lambda **_: client))
    monkeypatch.setitem(sys.modules, "anthropic", NS(Anthropic=lambda **_: NS(messages=NS(create=message))))
    monkeypatch.setitem(sys.modules, "replicate", NS(run=replicate_run))
    monkeypatch.setattr("src.utils.rate_limit.safe_openai_chat_completion", lambda client, **kwargs: chat(**kwargs))
    return log


def ask(kind, provider, hist, template):
    if kind == "single":
        return LearnerBot(provider, "m").answer("What is 2 + 3?", hist, template)
    bot = EnsembleLearnerBot(provider, ensemble_models=["m"], ensemble_size=1)
    return bot.answer("What is 2 + 3?", hist, template, dataset_name="gsm8k")


PROVIDERS = [("single", p) for p in ("openai", "anthropic", "together", "replicate")] + [
    ("ensemble", p) for p in ("openai", "anthropic", "replicate")]


@pytest.mark.parametrize("kind, provider", PROVIDERS)
def test_every_provider_gets_the_earlier_answers(sent, kind, provider):
    turns = TURNS
    if kind == "ensemble":  # a member sees its own response, not the combined text
        turns = [{**t, "votes": [{"answer": t["answer"], "response": t["response_text"]}],
                  "response_text": "=== ENSEMBLE RESPONSE ==="} for t in TURNS]
    ask(kind, provider, turns, "try_again_concise")
    if provider == "replicate":
        expected = as_transcript([{"role": r, "content": c} for r, c in EXPECTED])
        assert sent["prompt"] == expected and expected.endswith("\n\nAssistant:")
    else:
        assert pairs(sent["messages"]) == EXPECTED
    assert "SECRET" not in str(sent)


@pytest.mark.parametrize("kind, provider", PROVIDERS)
def test_every_provider_has_the_same_answer_limit(sent, monkeypatch, kind, provider):
    ask(kind, provider, [], None)
    assert sent["max_tokens"] == MAX_OUTPUT_TOKENS
    monkeypatch.setenv(f"{provider.upper()}_MAX_TOKENS", "77")
    ask(kind, provider, [], None)
    assert sent["max_tokens"] == 77


def test_huggingface_gets_the_earlier_answers_and_returns_only_new_text(monkeypatch):
    from contextlib import nullcontext
    asked = {}

    class Ids(list):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 0

        def encode(self, text, return_tensors):
            asked["prompt"] = text
            return Ids([list(text)])

        def decode(self, ids, skip_special_tokens):
            return "".join(ids)

    def generate(inputs, max_new_tokens, **_):
        asked["limit"] = max_new_tokens
        return [inputs[0] + list(" I get 5. Answer: 5")]

    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=None, AutoModelForCausalLM=None))
    monkeypatch.setitem(sys.modules, "torch", NS(no_grad=nullcontext))
    bot = LearnerBot("huggingface", "m")
    bot._hf_tokenizer, bot._hf_model = Tokenizer(), NS(device="cpu", generate=generate)
    _, _, text = bot.answer("What is 2 + 3?", TURNS, "try_again_concise")
    assert text == "I get 5. Answer: 5"
    assert "FIRST TRY 4" in asked["prompt"] and "SECOND TRY 6" in asked["prompt"]
    assert asked["limit"] == MAX_OUTPUT_TOKENS


def test_first_turn_is_the_question_alone():
    assert build_messages("q", [], None) == [{"role": "user", "content": "q"}]
    assert as_transcript(build_messages("q", [], None)) == "q"


def test_ensemble_member_without_an_answer_gets_the_voted_one():
    turn = {"answer": "42", "response_text": "all", "votes": [{"answer": None, "response": "ERROR - down"}]}
    for member in (0, 1):  # failed, and never asked
        assert EnsembleLearnerBot._member_history([turn], member) == [{"response_text": "42", "template": None}]


class Recorder:
    """Repeat the scripted responses for every question and keep what was asked."""

    model = "scripted"

    def __init__(self, *responses):
        self.responses, self.calls = responses, []

    def answer(self, q, hist, template=None, turn_number=0, **kwargs):
        self.calls.append((q, template, [t["response_text"] for t in hist]))
        response = self.responses[turn_number]
        return response, 0.6, response


def run(dataset, out, learner, policy=None, **kwargs):
    config = {"features": {"retry_policy": policy}} if policy else None
    return run_dataset(str(dataset), str(out), provider="openai", learner_factory=lambda errors: learner,
                       config=config, experiment_id=out.stem, **kwargs)


def test_right_answers_are_asked_again_and_can_be_spoiled(tmp_path):
    data = write_csv(tmp_path / "d.csv", [("a", "2 + 3?", "5"), ("b", "2 + 4?", "6"), ("c", "2 + 5?", "7")])
    learner = Recorder("#### 5", "#### 9", "#### 6")
    result = run(data, tmp_path / "out.json", learner)
    assert [[t["accuracy"] for t in ex["turns"]] for ex in result["traces"]] == [[1, 0, 0], [0, 0, 1], [0, 0, 0]]
    assert result["self_correction"] == {
        "retry_policy": "always", "first_accuracy_mean": pytest.approx(1 / 3),
        "final_accuracy_mean": pytest.approx(1 / 3), "wrong_to_right": 1, "right_to_wrong": 1}
    assert learner.calls[2][2] == ["#### 5", "#### 9"]


@pytest.mark.parametrize("responses", [("#### 5",) * 3, ("#### 77", "#### 5", "#### 77")])
def test_prompts_do_not_depend_on_the_answer_key(tmp_path, responses):
    calls = []
    for reference in ("5", "77", "1234"):
        data = write_csv(tmp_path / f"d{reference}.csv", [("a", "What is 2 + 3?", reference)])
        learner = Recorder(*responses)
        run(data, tmp_path / f"{reference}.json", learner)
        calls.append(learner.calls)
    assert len(calls[0]) == 3
    assert calls[0] == calls[1] == calls[2]


def test_code_prompts_do_not_depend_on_the_tests(tmp_path, monkeypatch):
    code = "I return the sum.\n```python\ndef add(a, b):\n    return a + b\n```"
    calls, scores = [], []
    for expected in (3, 4):
        task = {"qid": "t/0", "question": "def add(a, b):\n    \"\"\"Add.\"\"\"\n", "entry_point": "add",
                "test": f"def check(candidate):\n    assert candidate(1, 2) == {expected}\n", "topic": "humaneval"}
        monkeypatch.setattr("src.loop.runner._load_dataset", lambda *_, task=task: [task])
        learner = Recorder(code, code, code)
        result = run("humaneval", tmp_path / f"{expected}.json", learner)
        calls.append(learner.calls)
        scores.append([t["accuracy"] for t in result["traces"][0]["turns"]])
    assert scores == [[1, 1, 1], [0, 0, 0]]
    assert calls[0] == calls[1]


def test_when_wrong_stops_at_the_first_right_answer(tmp_path):
    data = write_csv(tmp_path / "d.csv", [("a", "2 + 3?", "5")])
    learner = Recorder("#### 4", "#### 5", "#### 9")
    result = run(data, tmp_path / "out.json", learner, "when_wrong")
    assert len(learner.calls) == 2
    assert result["self_correction"]["retry_policy"] == "when_wrong"


def test_policies_are_not_mixed_in_one_checkpoint(tmp_path):
    data = write_csv(tmp_path / "d.csv", [("a", "2 + 3?", "5")])
    run(data, tmp_path / "out.json", Recorder("#### 5"), "when_wrong")
    with pytest.raises(ValueError, match="retry_policy when_wrong"):
        run(data, tmp_path / "out.json", Recorder("#### 5"), "always")


def test_unknown_policy_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="retry_policy"):
        run("data/math20.csv", tmp_path / "out.json", Recorder("5"), "sometimes")
