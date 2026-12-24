import csv
import json

import pytest

from src.ensemble.learner import EnsembleLearnerBot
from src.ensemble.metrics import EnsembleMetrics
from src.ensemble.runner import run_dataset

MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
PROMPT = "You are a math problem solver.\n\nQuestion:\nWhat is 6 * 7?"


@pytest.fixture
def replies(monkeypatch):
    """Map model name to its reply; no network."""
    table, asked = {}, []

    def call(self, q, template=None, provider=None, model=None, *args, **kwargs):
        asked.append(model)
        reply = table[model]
        if isinstance(reply, Exception):
            raise reply
        return reply, 0.6, reply

    monkeypatch.setattr(EnsembleLearnerBot, "_call_heterogeneous_model", call)
    table["asked"] = asked
    return table


def bot(**kwargs):
    kwargs.setdefault("voting_strategy", "majority_with_confidence")
    return EnsembleLearnerBot("openai", ensemble_models=list(MODELS), ensemble_size=3, **kwargs)


@pytest.mark.parametrize("strategy", ["majority_with_confidence", "weighted_confidence", "consensus_detection", "adaptive"])
def test_votes_are_on_answers_not_on_wording(replies, strategy):
    replies.update({
        MODELS[0]: "Six sevens make 42.\n#### 42",
        MODELS[1]: "I add: 6 * 7 = 41\n#### 41",
        MODELS[2]: "It is well known that the result is 42",
    })
    learner = bot(voting_strategy=strategy)
    answer, _, _ = learner.answer(PROMPT, [], dataset_name="gsm8k")
    assert answer == "42"
    assert [v["answer"] for v in learner.last_votes] == ["42", "41", "42"]


def test_code_votes_return_code(replies):
    good = "Here:\n```python\ndef add(a, b):\n    return a + b\n```"
    replies.update({MODELS[0]: good, MODELS[1]: "def add(a, b):\n    return a - b", MODELS[2]: good})
    answer, _, _ = bot().answer("You are a Python programmer.\nProblem:\ndef add(a, b):", [], dataset_name="humaneval")
    assert "return a + b" in answer and "```" not in answer


def test_failed_member_does_not_vote(replies):
    replies.update({MODELS[0]: ValueError("invalid api key"), MODELS[1]: "#### 7", MODELS[2]: "#### 7"})
    learner = bot()
    assert learner.answer(PROMPT, [], dataset_name="gsm8k")[0] == "7"
    assert learner.last_votes[0]["answer"] is None
    assert learner.last_voting["valid_votes"] == 2


def test_early_stopping_when_majority_is_decided(replies):
    replies.update({m: "#### 42" for m in MODELS})
    learner = bot(cost_optimization={"enabled": True, "early_stopping": True})
    learner.answer(PROMPT, [], dataset_name="gsm8k")
    assert replies["asked"] == MODELS[:2]
    assert learner.last_voting["stopped_early"] == "majority_decided"


def test_cost_limit_still_asks_one_model(replies):
    replies.update({m: "#### 42" for m in MODELS})
    learner = bot(cost_optimization={"enabled": True, "max_cost_per_question": 0.0005})
    assert learner.answer(PROMPT, [], dataset_name="gsm8k")[0] == "42"
    assert replies["asked"] == MODELS[:1]
    assert learner.last_voting["stopped_early"] == "cost_limit"


def test_dynamic_sizing(replies):
    replies.update({m: "#### 42" for m in MODELS})
    sizing = {"enabled": True, "min_size": 2, "max_size": 3,
              "early_stopping": {"consensus_threshold": 0.8, "confidence_threshold": 0.5}}
    learner = bot(dynamic_sizing=sizing)
    learner.answer(PROMPT, [], dataset_name="gsm8k")
    assert len(replies["asked"]) == 2 and learner.last_voting["stopped_early"] == "consensus_reached"
    assert len(bot(dynamic_sizing={**sizing, "max_size": 2}).ensemble_configs) == 2


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        bot(voting_strategy="coin_flip")


def test_metrics_score_each_model_on_its_own_answers(replies, tmp_path):
    data = tmp_path / "d.csv"
    with open(data, "w", newline="") as f:
        csv.writer(f).writerows([["qid", "question", "ground_truth"], ["a", "6 * 7?", "42"], ["b", "again?", "42"]])
    replies.update({MODELS[0]: "#### 42", MODELS[1]: "#### 41", MODELS[2]: "#### 42"})
    out = tmp_path / "traces.json"
    config = {"ensemble_models": list(MODELS), "ensemble_size": 3, "voting_strategy": "majority_with_confidence"}
    result = run_dataset(str(data), str(out), provider="openai", config=config, experiment_id="e")
    assert result["summary"]["final_accuracy_mean"] == 1.0

    metrics = EnsembleMetrics().analyze_ensemble_experiment(str(out))
    models = metrics["individual_performance"]["individual_model_metrics"]
    assert {name: m["accuracy"] for name, m in models.items()} == {
        "openai:gpt-4o-mini": 1.0, "openai:gpt-4o": 0.0, "openai:gpt-3.5-turbo": 1.0}
    assert metrics["disagreement_metrics"]["disagreement_rate"] == 1.0
    assert metrics["voting_analysis"]["average_consensus_ratio"] == 0.667
    json.dumps(metrics)
