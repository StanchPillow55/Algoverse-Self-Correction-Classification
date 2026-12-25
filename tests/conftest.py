"""Keep tests offline and out of the repository's own result folders."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TOGETHER_API_KEY", "REPLICATE_API_TOKEN", "HUGGINGFACE_API_KEY")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name in _KEYS or name.startswith("ENSEMBLE_") or name in ("DEMO_MODE", "PROVIDER", "PASS_K", "SEEDS"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("RUN_ID", "pytest")
    # Runs write to runs/ and outputs/ in the working directory and read data/ from it.
    work = tmp_path / "work"
    work.mkdir()
    for name in ("data", "configs", "rts_templates.json"):
        (work / name).symlink_to(ROOT / name)
    monkeypatch.chdir(work)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
