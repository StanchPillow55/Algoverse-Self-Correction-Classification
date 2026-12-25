import json
import sys

import pytest

import run_ensemble_experiments
import run_full_scale_study as study
from src.scaling.analysis import analyze_scaling_results, fit_power_law


def test_demo_study_runs_offline_and_can_be_analysed(tmp_path, monkeypatch):
    out = tmp_path / "study"
    monkeypatch.setenv("DEMO_MODE", "0")  # the mode must switch this on itself
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("demo mode must not ask"))
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "demo", "--datasets", "gsm8k,humaneval",
                                      "--models", "gpt-4o-mini,claude-haiku", "--max-samples", "3",
                                      "--output", str(out)])
    with pytest.raises(SystemExit) as stop:
        study.main()
    assert stop.value.code == 0
    saved = json.loads((out / "full_scale_study_results.json").read_text())
    assert [e["results"]["summary"]["items"] for e in saved["experiments"]] == [3, 3, 3, 3]

    result = analyze_scaling_results(out)
    assert {(r.model_name, r.task_type, r.num_samples) for r in result["scaling_results"]} == {
        (m, d, 3) for m in ("GPT-4o-mini", "Claude Haiku") for d in ("gsm8k", "humaneval")}


def test_paid_mode_asks_first_and_can_be_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    monkeypatch.setattr(study, "run_dataset", lambda **_: pytest.fail("started without consent"))
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "validation", "--output", str(tmp_path / "s")])
    with pytest.raises(SystemExit) as stop:
        study.main()
    assert stop.value.code == 1


def test_estimate_covers_only_what_was_chosen(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "estimate", "--models", "gpt-4o",
                                      "--datasets", "gsm8k", "--output", str(tmp_path / "s")])
    study.main()
    cost = json.loads((tmp_path / "s" / "cost_estimate.json").read_text())
    # 1000 questions x 1500 tokens x $0.0025 per 1000 tokens
    assert cost["total_estimated_cost_usd"] == pytest.approx(3.75)
    # Three turns that send the earlier answers again: 1 + 2 + 3 single turns
    assert cost["worst_case_cost_usd"] == pytest.approx(22.5)


def test_names():
    assert study.parse_names(["a,b", "c"], ["a", "b", "c"], "x") == ["a", "b", "c"]
    assert study.parse_names(["all"], ["a", "b"], "x") == ["a", "b"]
    with pytest.raises(SystemExit):
        study.parse_names(["nope"], ["a"], "x")


def test_power_law_recovers_known_parameters():
    sizes = [2, 8, 32, 128]
    fit = fit_power_law(sizes, [0.05 * s ** 0.3 for s in sizes])
    assert fit.scaling_exponent == pytest.approx(0.3, abs=1e-4)
    assert fit.coefficient == pytest.approx(0.05, abs=1e-4)


def test_ensemble_batch_runs_every_config(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    results = run_ensemble_experiments.run_batch_ensemble_experiments(
        "configs/ensemble_experiments", "data/math20.csv", str(tmp_path), config_override_fn=lambda c: c)
    assert len(results) == 17
    assert {r["status"] for r in results.values()} == {"success"}
    assert {r["results"]["final_accuracy_mean"] for r in results.values()} == {1.0}


def test_filler_dataset_is_refused(tmp_path):
    runner = study.FullScaleStudyRunner(output_dir=str(tmp_path), max_samples=5, demo=True)
    with pytest.raises(ValueError, match="not the real dataset"):
        runner.prepare_dataset_csv("mathbench", 5)
