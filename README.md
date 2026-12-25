# Algoverse: Self-Correction Scaling Study

Code for studying how well language models correct their own wrong answers, and
whether that changes with model size. A learner (the model) answers a question, a
teacher labels the likely error and picks a coaching prompt, and the learner sees its
earlier answers and tries again, for a set number of turns. Every turn is saved.

It runs on GSM8K, HumanEval, SuperGLUE, MathBench and ToolQA questions with OpenAI,
Anthropic, Replicate, Together and Hugging Face models, alone or as a voting ensemble.

**Read [Known problems with recorded results](#known-problems-with-recorded-results)
before using any number in this repository.**

## Set up

```bash
git clone https://github.com/StanchPillow55/Algoverse-Self-Correction-Classification.git
cd Algoverse-Self-Correction-Classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The repository holds about 140,000 files, most of them saved runs, so the clone is slow.

For real models, put the keys you need in a `.env` file, which git ignores:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `REPLICATE_API_TOKEN`, `TOGETHER_API_KEY`.
See [docs/API_KEYS_SETUP.md](docs/API_KEYS_SETUP.md).

## Try it without keys

```bash
export DEMO_MODE=1
python -m src.main run --dataset data/math20.csv --max-turns 2 --out outputs/demo/math.json --provider demo
python run_full_scale_study.py --mode demo --datasets gsm8k --models gpt-4o-mini
python run_ensemble_experiments.py --dataset gsm8k --subset subset_20 --demo
```

Demo mode makes no network calls. It solves plain arithmetic, answers "0" to anything
else, and does not execute HumanEval code. Its accuracy (0.0 on HumanEval and GSM8K) only
shows that the pipeline runs.

## Run experiments

One model on one dataset:

```bash
unset DEMO_MODE
python -m src.main run --dataset gsm8k --subset subset_100 --max-turns 3 \
  --provider openai --model gpt-4o-mini --out runs/gsm8k_gpt-4o-mini.json
```

- `--dataset` is a file (`.csv`, `.json`, `.jsonl`) or one of `gsm8k`, `humaneval`,
  `superglue`, `mathbench`, `toolqa`. A CSV needs the columns `qid`, `question` and
  `ground_truth`.
- `--subset subset_100` takes the first 100 questions.
- `--retry-policy` decides which questions get another turn; see
  [How the loop works](#how-the-loop-works).
- Answers may be up to 2048 tokens long for every provider. `OPENAI_MAX_TOKENS`,
  `ANTHROPIC_MAX_TOKENS`, `REPLICATE_MAX_TOKENS`, `TOGETHER_MAX_TOKENS` and
  `HUGGINGFACE_MAX_TOKENS` change it. Use the same value for models you compare.
- `--config configs/experiments/<name>.yaml` turns features on or off (baseline,
  confidence only, full system, and so on).
- A run resumes from `<out name>_checkpoint.jsonl` if you repeat the command. Questions
  that failed with an API error are tried again. `--no-resume` starts over.

The scaling study, over several models and datasets:

| Command | Questions per dataset | Estimated cost |
|---|---|---|
| `python run_full_scale_study.py --mode demo` | 20 | none |
| `python run_full_scale_study.py --mode estimate` | none, prints the cost | none |
| `python run_full_scale_study.py --mode validation` | 100 | $0.36 |
| `python run_full_scale_study.py --mode medium_scale` | 500 | $17 |
| `python run_full_scale_study.py --mode production` | 1000 | $1,470 |

`--models` and `--datasets` accept a list (`gpt-4o-mini,claude-haiku`) or `all`. The
script shows the estimate and asks before it spends money. It assumes three turns for
every question, 1500 tokens per question and answer, earlier answers sent again in each
turn, and the prices in `src/scaling/model_registry.py`. Those prices are not updated automatically.

Analyze a finished study:

```bash
python -c "
from pathlib import Path
from src.scaling.analysis import analyze_scaling_results
print(analyze_scaling_results(Path('full_scale_study_results')))
"
```

This fits `improvement = A * size^alpha` for each dataset. It needs at least three models
with a positive improvement; otherwise the fit is all zeros.

Ensembles and tool use:

```bash
python run_ensemble_experiments.py --config configs/ensemble_experiments/openai_basic.json \
  --dataset humaneval --subset subset_100
python -m src.ensemble.metrics outputs/ensemble_experiments/<id>/traces.json outputs/analysis
python run_toolqa_experiments.py --dataset data/scaling/toolqa_deterministic_100.json \
  --models claude-3-5-sonnet --max-questions 100
```

See [docs/ENSEMBLE_GUIDE.md](docs/ENSEMBLE_GUIDE.md) and
[docs/TOOLQA_GUIDE.md](docs/TOOLQA_GUIDE.md).

## Datasets

| Name | In the repository | Scoring |
|---|---|---|
| `gsm8k` | Full set, and fixed subsets of 5 to 1000 | Final number matches |
| `humaneval` | All 164 problems | The code passes the tests |
| `superglue` | BoolQ subsets of 100 and 500 | Same Yes/No, or same text |
| `mathbench` | Filler only: 16 different questions | Same expression |
| `toolqa` | Subsets of 100, 500 and 1000 | Same text, or number within 0.1% |

Download the full SuperGLUE and MathBench sets (`force=True` replaces the filler):

```bash
python -c "
from src.data.scaling_datasets import ScalingDatasetManager
manager = ScalingDatasetManager()
manager.download_dataset('superglue')
manager.download_dataset('mathbench', force=True)
"
```

`data/scaling/superglue_sample_{100,500,1000}.csv` and
`mathbench_sample_{100,500,1000}.csv` are placeholders ("Sample reasoning answer 1").
Do not use them for experiments.

`--subset` takes the first N questions; the scaling study draws a random sample with a
fixed seed. The two do not use the same questions.

## Output

For `--out runs/x.json`:

| Path | Contents |
|---|---|
| `runs/x.json` | Summary and every turn: answer, full response, error label, template, accuracy |
| `runs/x_checkpoint.jsonl` | Finished and failed questions, used to resume |
| `runs/reasoning_traces/{math,code}/<qid>/turn_N_reasoning.txt` | Full responses as text |
| `runs/csv_results/` | Tables per question, per turn and per run |
| `runs/<time>__<dataset>__.../` | Config, metrics with a 95% interval, traces, per-turn files |
| `outputs/csv_results/`, `outputs/enhanced_traces/` | The same results as tables and text |

A study writes to `full_scale_study_results/`, with `full_scale_study_results.json` and
`cost_estimate.json` at the top.

## How the loop works

1. The learner answers. The answer is extracted from the text and scored against the
   reference.
2. The teacher (`src/agents/teacher.py`, and `src/agents/code_bias_detector.py` for code)
   labels a likely bias with simple rules: anchoring, availability, hindsight,
   overgeneralization or confirmation.
3. `src/rts/policy.py` picks a coaching template from the label and the confidence. The
   learner gets the question, its earlier answers and the template's text, and answers
   again.

`--retry-policy` (or `features: retry_policy:` in a config) sets who gets another turn:

| Policy | Asked again | Template chosen from | Measures |
|---|---|---|---|
| `always` (default) | Every question, every turn | The answer only | Whether a model notices and corrects its own mistakes |
| `when_wrong` | Wrong answers only | The answer, the reference and the test results | Correction after being told that the answer is wrong |

`self_correction` in the output compares first and last answers, including right answers
that became wrong (`right_to_wrong`). A run cannot be resumed with another policy.

What this means for conclusions:

- With `always`, scores can go down across turns. With `when_wrong` they cannot, so an
  improvement there is not evidence of self-correction.
- In each turn, `teacher_bias` and `accuracy` are computed with the reference, for
  analysis. `evaluator_bias_label_before` is the label that chose the template.
- Model sizes in the registry are guesses for the closed models. OpenAI and Anthropic do
  not publish them, so any fit against size depends on those guesses.
- HumanEval runs generated code on your machine with a time limit. That is not a strong
  sandbox ([docs/harness_sandbox.md](docs/harness_sandbox.md)).

## Known problems with recorded results

The saved runs and the reports in the repository root were made with earlier code. The
runs are unchanged. The code has been fixed, so new runs will not match them.

- **Failed API calls were scored as wrong answers.** In `tracked_runs/` (on the `backup/wip-2026-11-03` branch), 9 of 14 trace
  files hold nothing but 401 or 404 errors: all Claude Sonnet runs, Claude Haiku on
  MathBench, and GPT-4o-mini on MathBench and SuperGLUE. About half of the turns in Claude
  Haiku on SuperGLUE are errors too.
- **SuperGLUE answers could not be scored.** The comparison looked for numbers, so "Yes"
  against "Yes" counted as wrong. MathBench compared only the last number.
- **Some datasets were filler.** See [Datasets](#datasets).
- **Ensembles did not vote on answers.** They compared whole responses.
- **The model received the name of the coaching template**, such as `counter_anchor_v1`,
  not its text.
- **Self-correction was not tested.** No model was shown its earlier answer, and only
  answers that the answer key called wrong were asked again.
- **Claude and Replicate answers were cut off at 256 tokens** (1024 for code), while
  OpenAI models had up to 2048.
- **Correct HumanEval code was scored as wrong.** The scorer dropped imports and helper
  functions and cut functions short. Scoring the saved first answers again, without new
  model calls, raises GPT-4o-mini from 123 to 144 of 164 and Claude Haiku from 61 to 123.
- **Some ToolQA answers were chosen using the reference.** See the ToolQA guide.

Only the GSM8K and HumanEval runs of GPT-4o-mini and Claude Haiku in `tracked_runs/` are
free of API errors. Scaling exponents and size thresholds in the drafts and reports need
new runs before they are used.

## Tests

```bash
python -m pytest -m "not network"
```

The tests use mocked model replies and need no keys. No test calls a real model, and the
fixed code has not been run against a live API.

## More

- [docs/TEACHER_LEARNER.md](docs/TEACHER_LEARNER.md): labels, confidence and templates
- [docs/API_ERROR_HANDLING.md](docs/API_ERROR_HANDLING.md) and
  [CHECKPOINT_SYSTEM.md](CHECKPOINT_SYSTEM.md): errors and resuming
- [docs/supported_datasets.md](docs/supported_datasets.md): dataset formats

There is no license file yet. Ask the authors before reusing the code.
