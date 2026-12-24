"""Read experiment traces in any of the layouts this project writes.

run_dataset writes {"traces": [...]}; the run directory holds {"items": [...]}
with other field names. Reports need one shape, so both are converted here.
"""
import json
from pathlib import Path
from typing import Any, Dict, List


def _normalize(trace: Dict[str, Any]) -> Dict[str, Any]:
    trace = dict(trace)
    trace.setdefault("qid", trace.get("id", "unknown"))
    trace.setdefault("id", trace["qid"])
    turns = []
    for turn in trace.get("turns") or []:
        turn = dict(turn)
        turn.setdefault("is_correct", bool(turn.get("accuracy", 0)))
        turn.setdefault("accuracy", int(bool(turn["is_correct"])))
        if turn.get("model_reported_confidence") is None:
            confidence = turn.get("confidence", turn.get("self_conf"))
            turn["model_reported_confidence"] = 0.0 if confidence is None else confidence
        turns.append(turn)
    if turns:
        turns[-1].setdefault("response_is_final", True)
    trace["turns"] = turns
    if "final_accuracy" not in trace:
        final = trace.get("final") or {}
        correct = final.get("correct", trace.get("final_correct"))
        if correct is None:
            correct = turns[-1]["is_correct"] if turns else False
        trace["final_accuracy"] = int(bool(correct))
        if turns and "answer" not in turns[-1] and "predicted" in final:
            turns[-1]["answer"] = final["predicted"]
    return trace


def load_traces(path) -> List[Dict[str, Any]]:
    """Return the traces in a JSON or JSONL file, or [] if there are none."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = []
        for line in text.splitlines():
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if isinstance(data, dict):
        meta = data.get("meta") or {}
        records = data.get("traces") or data.get("items") or ([data] if "turns" in data else [])
        records = [
            {**{k: meta[k] for k in ("model", "dataset") if k in meta}, **record} for record in records
        ]
    else:
        records = data
    return [_normalize(r) for r in records if isinstance(r, dict) and "turns" in r]
