import csv
import json
from pathlib import Path

import pytest

from src.agents.learner import LearnerBot
from src.loop.runner import _load_dataset, run_dataset
from src.rts.instructions import instruction_text


class ScriptedLearner:
    """Return prepared responses in order and remember how it was called."""

    model = "scripted"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def answer(self, q, hist, template=None, **kwargs):
        self.calls.append((q, template))
        response = self.responses.pop(0)
        if response.startswith("ERROR_"):
            return response, 0.1, "Error code: 401 - bad key"
        return response, 0.6, response


def write_csv(path, rows, topic="t"):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "question", "ground_truth", "topic"])
        writer.writerows([*row, topic] for row in rows)
    return str(path)


def run(dataset, out, learner, retry_policy="when_wrong", **kwargs):
    """These tests script one answer per question, so only wrong answers are retried."""
    kwargs.setdefault("experiment_id", Path(out).stem)
    kwargs["config"] = {**kwargs.get("config", {}), "features": {"retry_policy": retry_policy}}
    return run_dataset(str(dataset), str(out), provider="openai", learner_factory=lambda errors: learner, **kwargs)


def test_boolean_answers_are_scored(tmp_path):
    data = write_csv(tmp_path / "superglue_x.csv", [("a", "Is it?", "Yes"), ("b", "Is it?", "No")])
    result = run(data, tmp_path / "o" / "out.json", ScriptedLearner("Final Answer: Yes", "Final Answer: No"))
    assert result["summary"] == {"items": 2, "failed_items": 0, "final_accuracy_mean": 1.0}


def test_wrong_answer_is_retried_with_a_template(tmp_path):
    learner = ScriptedLearner("the answer is 4", "the answer is 5")
    data = write_csv(tmp_path / "d.csv", [("a", "What is 2 + 3?", "5")])
    result = run(data, tmp_path / "out.json", learner)
    turns = result["traces"][0]["turns"]
    assert [t["accuracy"] for t in turns] == [0, 1]
    assert learner.calls[0][1] is None and learner.calls[1][1] == turns[1]["template"]


def test_learner_sends_coaching_text_not_template_id(monkeypatch):
    seen = []
    monkeypatch.setattr(LearnerBot, "_call_openai", lambda self, q, template, *a: seen.append(template) or ("x", 0.5, "x"))
    LearnerBot("openai").answer("q", [], template="counter_anchor_v1")
    assert "first principles" in seen[0]
    assert instruction_text("step_by_step_debug_v1") != "step_by_step_debug_v1"
    assert instruction_text("just words") == "just words"


def test_api_error_is_not_a_wrong_answer_and_is_retried_on_resume(tmp_path):
    data = write_csv(tmp_path / "d.csv", [("a", "2 + 2?", "4"), ("b", "3 + 3?", "6")])
    out = tmp_path / "out.json"
    first = run(data, out, ScriptedLearner("4", "ERROR_APIConnectionError"))
    assert first["summary"] == {"items": 1, "failed_items": 1, "final_accuracy_mean": 1.0}
    second = run(data, out, ScriptedLearner("6"))
    assert second["summary"] == {"items": 2, "failed_items": 0, "final_accuracy_mean": 1.0}
    # The answer from the first run is kept in the final file.
    assert [t["turns"][0]["answer"] for t in json.loads(out.read_text())["traces"]] == ["4", "6"]


def test_no_resume_starts_again(tmp_path):
    data = write_csv(tmp_path / "d.csv", [("a", "2 + 2?", "4")])
    out = tmp_path / "out.json"
    run(data, out, ScriptedLearner("4"))
    learner = ScriptedLearner("4")
    run(data, out, learner, config={"checkpoint": {"resume": False}})
    assert len(learner.calls) == 1
    assert list(tmp_path.glob("out_checkpoint.jsonl.*.old"))


def test_two_outputs_in_one_folder_do_not_share_a_checkpoint(tmp_path, monkeypatch, capsys):
    from src import main as _  # noqa: F401
    import sys
    module = sys.modules["src.main"]
    monkeypatch.setenv("DEMO_MODE", "1")
    for name in ("one", "two"):
        monkeypatch.setattr("sys.argv", ["main", "run", "--dataset", "data/math20.csv",
                                         "--out", str(tmp_path / f"{name}.json"), "--provider", "demo"])
        module.main()
        assert len(json.loads((tmp_path / f"{name}.json").read_text())["traces"]) == 3
    assert "Skipping completed" not in capsys.readouterr().out


def test_run_directory_reports_have_content(tmp_path):
    data = write_csv(tmp_path / "d.csv", [("HumanEval/0", "2 + 2?", "4"), ("b", "3 + 3?", "6")])
    result = run(data, tmp_path / "out.json", ScriptedLearner("4", "6"))
    with open(result["csv_outputs"]["final_answers"]) as f:
        rows = list(csv.DictReader(f))
    assert [(r["sample_id"], r["final_answer"], r["final_accuracy"], r["question"]) for r in rows] == [
        ("HumanEval/0", "4", "1", "2 + 2?"), ("b", "6", "1", "3 + 3?")]
    metrics = json.loads(Path(result["enhanced_traces"]["summary_metrics"]).read_text())
    assert metrics["overall_metrics"]["correct_samples"] == 2


def test_dataset_file_is_loaded_whatever_its_name(tmp_path):
    path = write_csv(tmp_path / "my_gsm8k_rows.csv", [("a", "q", "1")])
    assert [r["qid"] for r in _load_dataset(path)] == ["a"]


def test_subsets_are_the_first_rows():
    twenty, hundred = _load_dataset("gsm8k", "subset_20"), _load_dataset("gsm8k", "subset_100")
    assert len(twenty) == 20 and len(hundred) == 100
    assert twenty == hundred[:20]
    assert len(_load_dataset("humaneval", "subset_20")) == 20
    assert len(_load_dataset("humaneval", "full")) == 164


@pytest.mark.parametrize("name, subset, error", [
    ("missing.csv", None, FileNotFoundError),
    ("superglue", "subset_20", FileNotFoundError),  # full data is a download
    ("gsm8k", "subset_x", ValueError),
])
def test_dataset_problems_raise_instead_of_loading_something_else(name, subset, error):
    with pytest.raises(error):
        _load_dataset(name, subset)
