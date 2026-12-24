"""Run a dataset with an ensemble instead of a single model.

The question loop, scoring, checkpoints and reports are the ones in
src/loop/runner.py; only the learner differs.
"""
import os
from typing import Any, Dict

from src.ensemble.learner import EnsembleLearnerBot
from src.loop.runner import _load_dataset  # noqa: F401  (imported from here by the sampling scripts)
from src.loop.runner import run_dataset as run_with_learner


def run_dataset(
    dataset_csv: str,
    traces_out: str = "outputs/traces.json",
    max_turns: int = 3,
    provider: str = "demo",
    model: str = None,
    k: int = 1,
    subset: str = None,
    config: Dict[str, Any] = None,
    experiment_id: str = "unknown",
    dataset_name: str = "unknown",
) -> Dict[str, Any]:
    config = config or {}
    members = config.get("ensemble_configs") or config.get("ensemble_models")
    size = int(os.getenv("ENSEMBLE_SIZE") or config.get("ensemble_size") or (len(members) if members else 3))

    cost = dict(config.get("cost_optimization") or {})
    if os.getenv("ENSEMBLE_MAX_COST_PER_QUESTION"):
        cost.update(enabled=True, max_cost_per_question=float(os.environ["ENSEMBLE_MAX_COST_PER_QUESTION"]))
    if os.getenv("ENSEMBLE_EARLY_STOPPING"):
        cost.update(enabled=True, early_stopping=os.environ["ENSEMBLE_EARLY_STOPPING"].lower() in ("1", "true"))

    def make_learner(error_handler):
        return EnsembleLearnerBot(
            provider=provider,
            model=model,
            ensemble_size=size,
            ensemble_models=config.get("ensemble_models"),
            ensemble_configs=config.get("ensemble_configs"),
            error_handler=error_handler,
            voting_strategy=config.get("voting_strategy"),
            cost_optimization=cost,
            dynamic_sizing=config.get("dynamic_sizing"),
        )

    return run_with_learner(
        dataset_csv=dataset_csv,
        traces_out=traces_out,
        max_turns=max_turns,
        provider=provider,
        model=model,
        k=k,
        subset=subset,
        config=config,
        experiment_id=experiment_id,
        dataset_name=dataset_name,
        learner_factory=make_learner,
        learner_type="ensemble",
    )
