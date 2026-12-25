from src.utils.dataset_loader import read_csv_flexible
import json, os, re
from pathlib import Path
from typing import Any, Callable, Dict, List
from src.utils.trace_logger import TraceLogger
from src.utils.multi_turn_error_handler import create_multi_turn_error_handler
from src.metrics.accuracy import dataset_kind, extract_answer, humaneval_pass_at_k, score_answer
from src.utils.tracing import RunWriter, RunMeta, sha256_text
from src.utils.ci_bootstrap import mean_ci95
from src.utils.harness_parity import harness_versions
from dataclasses import asdict

from src.agents.learner import LearnerBot
from src.agents.teacher import detect_bias, combine_confidence
from src.rts.policy import select_template
from src.evaluator_feedback import coaching_from_bias

# HumanEval support
from src.data.humaneval_loader import load_humaneval_dataset
from src.eval.humaneval_scorer import score_humaneval_candidate
from src.data.gsm8k_loader import load_gsm8k_dataset

# Enhanced trace formatting and CSV output
from src.utils.enhanced_trace_formatter import EnhancedTraceFormatter
from src.utils.csv_output_formatter import CSVOutputFormatter

# Reasoning extraction and CSV formatting
from src.eval.reasoning_extractor import ReasoningExtractor
from src.eval.csv_formatter import ReasoningCSVFormatter


class ModelCallError(RuntimeError):
    """The learner could not get a response from the model."""


def _check_response(answer, response_text):
    """Raise if the learner returned an error marker instead of an answer.

    Learners report a failed call as "ERROR_<type>". Scoring that would record
    an outage as a wrong answer and mark the sample as done.
    """
    if isinstance(answer, str) and answer.startswith("ERROR_"):
        raise ModelCallError(f"{answer}: {response_text}"[:1000])


QNA_MAP = {"qid": ["qid","id"], "question": ["question","prompt"], "reference": ["ground_truth","answer"]}
def _auto_map_row(row: dict) -> tuple[str, str, str]:
    low = {str(k).lower().strip(): v for k, v in row.items()}
    def pick(keys): return next((str(low[k.lower()]) for k in keys if k.lower() in low and str(low.get(k.lower(),"")).strip()), "")
    return pick(QNA_MAP["qid"]), pick(QNA_MAP["question"]), pick(QNA_MAP["reference"])


def _subset_size(subset: str | None) -> int | None:
    """Turn "subset_100" into 100; None or "full" means everything."""
    if not subset or subset == "full":
        return None
    match = re.fullmatch(r"subset_(\d+)", subset)
    if not match:
        raise ValueError(f"Unknown subset {subset!r}; use subset_<number> or full")
    return int(match.group(1))


def _load_dataset(dataset_csv: str, subset: str = None) -> List[Dict[str, Any]]:
    """Load a dataset by file path or by name (humaneval, gsm8k, superglue, mathbench, toolqa).

    A path to an existing file always loads that file, whatever its name. A
    subset is the first N rows, so that runs are repeatable. Problems raise:
    falling back to other data could start a much larger paid run than asked.
    """
    size = _subset_size(subset)
    path = Path(dataset_csv)
    name = dataset_csv.lower()
    if path.is_file():
        if path.suffix in (".json", ".jsonl"):
            rows = load_gsm8k_dataset(str(path))
        else:
            rows = read_csv_flexible(dataset_csv).to_dict(orient="records")
    elif name.startswith(("http://", "https://")):
        rows = read_csv_flexible(dataset_csv).to_dict(orient="records")
    elif name == "humaneval":
        rows = load_humaneval_dataset()
    elif name in ("gsm8k", "superglue", "mathbench", "toolqa"):
        fixed = Path(f"data/scaling/{name}_deterministic_{size}.json")
        full = Path(f"data/scaling/{name}.json")
        if size and fixed.is_file():
            rows = load_gsm8k_dataset(str(fixed))
        elif name == "gsm8k" and not size:
            rows = load_gsm8k_dataset()
        elif full.is_file():
            rows = load_gsm8k_dataset(str(full))
        else:
            raise FileNotFoundError(
                f"No local data for {name!r} (looked for {fixed if size else full}). "
                "See 'Datasets' in README.md for how to download it."
            )
    else:
        raise FileNotFoundError(f"Dataset not found: {dataset_csv}")
    if not rows:
        raise ValueError(f"Dataset {dataset_csv} is empty")
    if size and len(rows) < size:
        print(f"⚠️ {dataset_csv} has only {len(rows)} rows, fewer than the {size} asked for")
    return rows[:size] if size else rows


# "always": every question gets all turns, and the coaching is chosen without the answer
# key, so the model has to notice its own mistakes and can also spoil a right answer.
# "when_wrong": only wrong answers are retried. The retry itself tells the model that it
# was wrong and accuracy cannot fall, so this measures correction with outside help.
RETRY_POLICIES = ("always", "when_wrong")


def _correction_summary(traces, retry_policy):
    """Compare each question's first and last answer."""
    pairs = [(t["turns"][0]["accuracy"], t["turns"][-1]["accuracy"]) for t in traces]
    return {
        "retry_policy": retry_policy,
        "first_accuracy_mean": sum(first for first, _ in pairs) / max(1, len(pairs)),
        "final_accuracy_mean": sum(last for _, last in pairs) / max(1, len(pairs)),
        "wrong_to_right": sum(last > first for first, last in pairs),
        "right_to_wrong": sum(last < first for first, last in pairs),
    }


def _add_votes(turn, learner, task, reference, kind):
    """Store and score what each ensemble member answered this turn."""
    votes = getattr(learner, "last_votes", None)
    if not votes:
        return
    scored = []
    for vote in votes:
        if vote["answer"] is None:
            correct = None
        elif task is not None:
            correct = int(bool(score_humaneval_candidate(task, vote["answer"]).get("passed")))
        else:
            correct = score_answer(vote["answer"], reference, kind)
        scored.append({**vote, "accuracy": correct})
    turn["votes"] = scored
    turn["voting"] = learner.last_voting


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
    learner_factory: Callable[[Any], Any] = None,
    learner_type: str = "standard",
) -> Dict[str, Any]:
    """Run every question through the learner/teacher loop and write the traces.

    learner_factory receives the API error handler and returns the learner; the
    ensemble runner uses it. The default is a single-model LearnerBot.
    """
    retry_policy = ((config or {}).get("features") or {}).get("retry_policy", "always")
    if retry_policy not in RETRY_POLICIES:
        raise ValueError(f"Unknown retry_policy {retry_policy!r}; use one of {RETRY_POLICIES}")

    # Ensure output directory exists
    output_dir = Path(traces_out).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize unified multi-turn error handler (replaces basic checkpointing)
    multi_turn_handler = create_multi_turn_error_handler(
        output_dir=output_dir,
        experiment_id=experiment_id,
        config=config,
        learner_type=learner_type
    )
    
    # Initialize experiment and check if it should proceed
    if not multi_turn_handler.initialize_experiment(dataset_name, provider, model or "unknown"):
        return {"error": "experiment_initialization_failed", "summary": {}}
    
    # Handle legacy checkpoint configuration
    checkpoint_config = config.get('checkpoint', {}) if config else {}
    shard_config = checkpoint_config.get('shard')
    
    if learner_factory:
        learner = learner_factory(multi_turn_handler.api_error_handler)
    else:
        learner = LearnerBot(provider=provider, model=model)
    # An ensemble returns the voted answer; its text holds every model's response.
    returns_final_answer = getattr(learner, "returns_final_answer", False)
    traces: List[Dict[str, Any]] = []
    
    # Initialize reasoning extractor and CSV formatter for full reasoning traces
    reasoning_extractor = ReasoningExtractor()
    csv_formatter = ReasoningCSVFormatter(output_dir / "csv_results")

    # Load dataset - supports both CSV and HumanEval formats
    rows = _load_dataset(dataset_csv, subset)
    
    # Apply shard filtering if specified
    if shard_config:
        try:
            shard_i, shard_n = map(int, shard_config.split('/'))
            if not (1 <= shard_i <= shard_n):
                raise ValueError(f"Invalid shard {shard_i}/{shard_n}")
            
            original_count = len(rows)
            rows = [row for idx, row in enumerate(rows) if idx % shard_n == (shard_i - 1)]
            print(f"🔀 Shard {shard_i}/{shard_n}: Processing {len(rows)}/{original_count} samples")
            
        except ValueError as e:
            print(f"❌ Invalid shard specification '{shard_config}': {e}")
            return {"error": f"Invalid shard: {e}", "summary": {}}
    
    # Initialize trace logger
    run_id = os.environ.get('RUN_ID', 'dev_run')
    split = os.environ.get('DATASET_SPLIT', 'unknown')
    git_sha = os.environ.get('GIT_COMMIT', '')
    logger = TraceLogger(run_id=run_id, dataset_split=split, git_commit=git_sha)
    logger.write_run_config({'dataset': dataset_csv, 'max_turns': max_turns, 'provider': provider, 'split': split, 'model': getattr(learner, 'model', provider)})

    # Apply feature flags from config
    enable_confidence = config.get('features', {}).get('enable_confidence', True) if config else True
    enable_error_awareness = config.get('features', {}).get('enable_error_awareness', True) if config else True
    enable_multi_turn = config.get('features', {}).get('enable_multi_turn', True) if config else True
    
    # Override max_turns if multi-turn is disabled
    if not enable_multi_turn:
        max_turns = 1

    def asks_again(turn, accuracy):
        """Whether another turn follows the one with this index and score."""
        return turn + 1 < max_turns and (retry_policy == "always" or accuracy == 0)

    def label_for_coaching(label, teacher_conf, question, answer, earlier, reasoning, is_code):
        """Return the error label and confidence that may influence the next prompt."""
        if retry_policy == "when_wrong" or not enable_error_awareness:
            return label, teacher_conf
        # Without the reference or the test results, which would reveal the answer key.
        return detect_bias(question, answer, "", earlier, reasoning_text=reasoning,
                           execution_result={}, is_code_task=is_code)

    # Track progress for checkpointing
    error_count = 0
    
    for idx, row in enumerate(rows):
        # Handle different data formats
        if isinstance(row, dict) and row.get('topic') == 'humaneval':
            # HumanEval format with direct fields
            qid = row.get('qid', f"humaneval_{idx}")
            q = row.get('question', '')
            # For HumanEval, reference includes entry_point and test cases for validation
            entry_point = row.get('entry_point', 'unknown')
            test_code = row.get('test', '')
            ref = f"Function: {entry_point}\nTest cases:\n{test_code}"
            task = row  # Store the full task for HumanEval scoring
            is_humaneval = True
        else:
            # Traditional CSV format
            qid_m, q, ref = _auto_map_row(row)
            qid = qid_m or f"q{idx+1}"
            task = None
            is_humaneval = False
            kind = dataset_kind(dataset_csv, row.get("topic", ""))
        
        # Check if sample should be processed using unified handler
        if not multi_turn_handler.start_sample_processing(qid, q):
            finished = multi_turn_handler.get_completed_trace(qid)
            if finished:
                if finished.get("retry_policy") != retry_policy:
                    raise ValueError(
                        f"The checkpoint for {traces_out} was made with retry_policy "
                        f"{finished.get('retry_policy') or 'when_wrong (older code)'}, not {retry_policy}. "
                        "Use another output file, or --no-resume to start again."
                    )
                traces.append(finished)
            continue
        
        # Start trace for this example  
        sample_id = qid
        ex = logger.start_example(problem_id=qid, text=q)
        
        # Wrap sample processing in error handling for checkpointing
        try:
            history: List[Dict[str, Any]] = []
            
            # Prepare prompt for HumanEval vs standard tasks - UPDATED FOR FULL REASONING
            if is_humaneval:
                prompt = (
                    "You are a Python programmer. Show your complete reasoning and thought process.\n\n"
                    "Think through the problem step by step, explain your approach, then implement the solution.\n"
                    "Include your reasoning, then provide the complete function definition.\n\nProblem:\n" + q + "\n\n"
                    "Please show your full reasoning process and then provide your implementation."
                )
            else:
                prompt = (
                    "You are a math problem solver. Show your complete reasoning and work.\n\n"
                    "Think through the problem step by step. Show all calculations and explain your reasoning.\n"
                    "Work through the problem completely and provide your final answer.\n\nQuestion:\n" + q + "\n\n"
                    "Please show all your work and reasoning, then state your final answer."
                )
            
            # First attempt - Get full reasoning trace
            raw_answer, self_conf, full_response_0 = learner.answer(prompt, history, template=None, 
                                                            experiment_id=experiment_id, dataset_name=dataset_name, 
                                                            sample_id=sample_id, turn_number=0)
            _check_response(raw_answer, full_response_0)

            # Save full reasoning trace to file
            dataset_type = "code" if is_humaneval else "math"
            reasoning_trace_file = reasoning_extractor.save_reasoning_trace(
                qid=sample_id, turn=0, reasoning_text=full_response_0,
                output_dir=output_dir, dataset_type=dataset_type
            )
            
            # Extract final answer from reasoning trace
            if is_humaneval:
                extracted_answer, reasoning_summary = reasoning_extractor.extract_code_answer(
                    full_response_0, task.get('entry_point', ''), q
                )
            else:
                extracted_answer = extract_answer(full_response_0, kind)
                _, reasoning_summary = reasoning_extractor.extract_math_answer(full_response_0)
            if returns_final_answer:
                extracted_answer = raw_answer

            # Use extracted answer for evaluation, fallback to raw if extraction fails
            a0 = extracted_answer if extracted_answer is not None else raw_answer
            
            # Score based on task type
            if is_humaneval:
                # pass@k via sampling (k from env or arg)
                k_try = int(os.getenv("PASS_K", str(k))) if k else int(os.getenv("PASS_K", "1"))
                passes = []
                score_result = score_humaneval_candidate(task, a0)
                execution_details = score_result.get('execution_result', {})
                passes.append(bool(score_result.get('passed', False)))
                for _ in range(max(0, k_try - 1)):
                    # For additional samples, also get full reasoning and extract
                    raw_sample, _, full_sample = learner.answer(prompt, history, template=None, 
                                              experiment_id=experiment_id, dataset_name=dataset_name, 
                                              sample_id=sample_id, turn_number=0)
                    extracted_sample, _ = reasoning_extractor.extract_code_answer(
                        full_sample, task.get('entry_point', ''), q
                    )
                    sample_answer = extracted_sample if extracted_sample is not None else raw_sample
                    sr = score_humaneval_candidate(task, sample_answer)
                    passes.append(bool(sr.get('passed', False)))
                acc0 = int(humaneval_pass_at_k(passes, max(1, k_try)) > 0)
            else:
                acc0 = score_answer(a0, ref, kind)
                execution_details = {}
            
            # Only run bias detection and confidence if enabled
            if enable_error_awareness:
                bias, tconf = detect_bias(
                    q, a0, ref, history, 
                    reasoning_text=full_response_0,
                    execution_result=execution_details,
                    is_code_task=is_humaneval
                )
            else:
                bias, tconf = "None", 0.5
            coach_bias, coach_conf = label_for_coaching(bias, tconf, q, a0, history, full_response_0, is_humaneval)
            
            if enable_confidence:
                conf = combine_confidence(self_conf, coach_conf, None)
            else:
                conf = 0.5

            turns = [{
                "answer": a0,  # Extracted answer for evaluation
                "raw_answer": raw_answer,  # Original learner output
                "response_text": full_response_0,  # Full reasoning trace
                "reasoning_trace_file": str(reasoning_trace_file),  # Path to saved reasoning trace
                "reasoning_summary": reasoning_summary,  # Summary of reasoning process
                "self_conf": round(self_conf,2), 
                "teacher_bias": bias,
                "teacher_conf": round(tconf,2),
                "combined_confidence": round(conf,2),
                "template": None, 
                "accuracy": acc0,
                "execution_details": execution_details if is_humaneval else {}
            }]
            
            _add_votes(turns[-1], learner, task, ref, None if is_humaneval else kind)

            # Log first turn
            coaching_feedback = coaching_from_bias(coach_bias)
            logger.on_turn(ex, turn_index=0, prompt=prompt, response_text=full_response_0, 
                          response_is_final=not asks_again(0, acc0), is_correct=bool(acc0),
                          evaluator_signal=('continue' if asks_again(0, acc0) else 'stop'),
                          model_reported_confidence=self_conf, 
                          evaluator_bias_label=coach_bias,
                          evaluator_feedback=coaching_feedback,
                          model_name=getattr(learner, 'model', provider),
                          task_type='humaneval' if is_humaneval else 'standard',
                          execution_details=execution_details if is_humaneval else None)

            # Multi-turn loop for all datasets when enabled
            if enable_multi_turn:
                acc_prev = acc0
                t = 1
                while asks_again(t - 1, acc_prev):
                    # Determine whether to reprompt
                    if enable_error_awareness:
                        reprompt, template = select_template(coach_bias, conf, False, len(history), is_code_task=is_humaneval)
                    else:
                        # If error awareness is disabled, use a generic retry template
                        reprompt, template = True, "try_again_concise"

                    if not reprompt:
                        break

                    # Preserve the bias used for template selection to align feedback with the chosen template
                    bias_for_template = coach_bias

                    # send template to learner - get full reasoning trace
                    raw_answer_1, self_conf, full_response_1 = learner.answer(prompt, history + turns, template=template, 
                                                                   experiment_id=experiment_id, dataset_name=dataset_name, 
                                                                   sample_id=sample_id, turn_number=t)
                    _check_response(raw_answer_1, full_response_1)

                    # Save reasoning trace for this turn
                    dataset_type_turn = "code" if is_humaneval else "math"
                    reasoning_trace_file_1 = reasoning_extractor.save_reasoning_trace(
                        qid=sample_id, turn=t, reasoning_text=full_response_1,
                        output_dir=output_dir, dataset_type=dataset_type_turn
                    )
                    
                    # Extract answer from reasoning trace
                    if is_humaneval:
                        extracted_answer_1, reasoning_summary_1 = reasoning_extractor.extract_code_answer(
                            full_response_1, task.get('entry_point', ''), q
                        )
                    else:
                        extracted_answer_1 = extract_answer(full_response_1, kind)
                        _, reasoning_summary_1 = reasoning_extractor.extract_math_answer(full_response_1)
                    if returns_final_answer:
                        extracted_answer_1 = raw_answer_1
                    a1 = extracted_answer_1 if extracted_answer_1 is not None else raw_answer_1

                    # Score based on task type
                    if is_humaneval:
                        score_result_1 = score_humaneval_candidate(task, a1)
                        execution_details = score_result_1.get('execution_result', {})
                        acc1 = int(score_result_1.get('passed', False))
                    else:
                        acc1 = score_answer(a1, ref, kind)
                        execution_details = {}

                    # Only run bias detection and confidence if enabled (after the new response)
                    if enable_error_awareness:
                        bias_after, tconf = detect_bias(
                            q, a1, ref, history + turns,
                            reasoning_text=full_response_1,
                            execution_result=execution_details,
                            is_code_task=is_humaneval
                        )
                    else:
                        bias_after, tconf = "None", 0.5
                    coach_bias, coach_conf = label_for_coaching(
                        bias_after, tconf, q, a1, history + turns, full_response_1, is_humaneval)
                    if enable_confidence:
                        conf = combine_confidence(self_conf, coach_conf, None)
                    else:
                        conf = 0.5

                    # Append turn details with both before/after bias and selected template
                    turns.append({
                        "answer": a1,  # Extracted answer for evaluation
                        "raw_answer": raw_answer_1,  # Original learner output
                        "response_text": full_response_1,  # Full reasoning trace
                        "reasoning_trace_file": str(reasoning_trace_file_1),  # Path to saved reasoning trace
                        "reasoning_summary": reasoning_summary_1,  # Summary of reasoning process
                        "self_conf": round(self_conf,2),
                        "teacher_bias": bias_after,
                        "teacher_conf": round(tconf,2),
                        "combined_confidence": round(conf,2),
                        "template": template,
                        "template_selected": template,
                        "evaluator_bias_label_before": bias_for_template,
                        "evaluator_bias_label_after": coach_bias,
                        "accuracy": acc1,
                        "execution_details": execution_details if is_humaneval else {}
                    })

                    _add_votes(turns[-1], learner, task, ref, None if is_humaneval else kind)

                    # Log this turn with feedback aligned to the bias used for template selection
                    coaching_feedback = coaching_from_bias(bias_for_template)
                    logger.on_turn(
                        ex,
                        turn_index=t,
                        prompt=f"Template: {template}",
                        response_text=full_response_1,
                        response_is_final=not asks_again(t, acc1),
                        is_correct=bool(acc1),
                        evaluator_signal=('continue' if asks_again(t, acc1) else 'stop'),
                        model_reported_confidence=self_conf,
                        evaluator_bias_label=bias_for_template,
                        evaluator_feedback=coaching_feedback,
                        model_name=getattr(learner, 'model', provider),
                        task_type='humaneval' if is_humaneval else 'standard',
                        template_selected=template,
                        evaluator_bias_label_after=coach_bias,
                        execution_details=execution_details if is_humaneval else None
                    )

                    t += 1
                    acc_prev = acc1

            # Finalize the trace for this example
            final_answer = turns[-1]["answer"]
            final_correct = bool(turns[-1]["accuracy"])
            logger.end_example(ex, final_answer=final_answer, final_correct=final_correct)
            
            # Complete sample processing using unified handler
            sample_data = {
                "qid": qid, 
                "question": q, 
                "reference": ref, 
                "turns": turns,
                "retry_policy": retry_policy,
                "final_accuracy": turns[-1]["accuracy"]
            }
            
            multi_turn_handler.complete_sample_processing(sample_data)
            traces.append(sample_data)
        
        except Exception as sample_error:
            error_count += 1
            print(f"❌ Error processing sample {qid}: {type(sample_error).__name__}: {sample_error}")
            
            # Handle sample error using unified handler
            should_continue = multi_turn_handler.handle_sample_error(
                sample_error, provider, getattr(learner, 'model', model or provider)
            )
            
            if not should_continue:
                print(f"🚨 Terminating experiment due to error handling decision")
                break
            
            # Continue with next sample
            continue

    summary = {
        "items": len(traces),
        "failed_items": error_count,
        "final_accuracy_mean": sum(t["final_accuracy"] for t in traces) / max(1,len(traces))
    }
    out = {"summary": summary, "self_correction": _correction_summary(traces, retry_policy), "traces": traces}
    with open(traces_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    
    # Generate CSV outputs with reasoning traces
    experiment_config = {
        'dataset_name': dataset_name,
        'model': getattr(learner, 'model', model),
        'provider': provider,
        'temperature': float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
        'max_turns': max_turns,
        'experiment_id': experiment_id
    }
    
    print("🔧 Generating CSV outputs with reasoning traces...")
    try:
        results_csv = csv_formatter.format_experiment_results(traces, experiment_config)
        summary_csv = csv_formatter.format_summary_results(traces, experiment_config) 
        turn_analysis_csv = csv_formatter.format_turn_analysis(traces)
        
        from src.eval.csv_formatter import create_analysis_dashboard
        dashboard = create_analysis_dashboard(
            [results_csv, summary_csv, turn_analysis_csv], 
            output_dir / "csv_results"
        )
        
        print(f"✅ CSV analysis complete. Dashboard: {dashboard}")
    except Exception as e:
        print(f"⚠️ CSV generation failed: {e}")

    # New: emit paper-ready run directory with per-turn artifacts and structured traces
    try:
        # Derive run metadata
        seeds_env = os.getenv("SEEDS", "1,2,3")
        seeds = [int(s) for s in seeds_env.split(",") if s.strip().isdigit()]
        temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
        model_name = getattr(learner, 'model', provider)
        arm = os.getenv('RUN_ID', 'dev').lower()
        dataset_name = 'humaneval' if (isinstance(rows[0], dict) and rows[0].get('topic') == 'humaneval') else Path(str(dataset_csv)).stem
        meta = RunMeta(
            arm=arm,
            model=model_name,
            dataset=dataset_name,
            seeds=seeds,
            temperature=temperature,
            max_turns=max_turns,
            harness_versions=harness_versions(),
            start_time=os.getenv('RUN_START', ''),
            end_time=os.getenv('RUN_END', ''),
            git_commit=os.getenv('GIT_COMMIT', '')
        )
        writer = RunWriter(Path('runs'))
        # Choose first seed for directory naming to keep deterministic single-run output
        run_dir = writer.make_run_dir(meta, seed=seeds[0] if seeds else 1)

        # Save config snapshot
        cfg_snapshot = {
            'dataset': dataset_csv,
            'subset': subset,
            'max_turns': max_turns,
            'retry_policy': retry_policy,
            'provider': provider,
            'model': model_name,
            'seeds': seeds,
            'temperature': temperature,
            'meta': {
                'git_commit': os.getenv('GIT_COMMIT', ''),
                'harness_versions': harness_versions(),
                'os': os.uname().sysname if hasattr(os, 'uname') else 'N/A',
            }
        }
        writer.write_config(run_dir, cfg_snapshot)

        # Build paper traces schema
        items = []
        for ex in traces:
            is_he = isinstance(rows[0], dict) and rows[0].get('topic') == 'humaneval'
            turns_schema = []
            for ti, t in enumerate(ex['turns']):
                # Write per-turn artifacts
                if is_he:
                    ref_path = writer.write_he_code(run_dir, ex['qid'], ti, t.get('answer',''))
                else:
                    # Try to get the actual response content from the turn data
                    response_content = t.get('response_text', '') or t.get('answer', '') or t.get('normalized_answer', '') or ''
                    ref_path = writer.write_gsm8k_cot(run_dir, ex['qid'], ti, response_content)
                # Write prompt template record
                prompt_text = t.get('template') or ''
                prompt_ref = None
                if prompt_text:
                    prompt_ref = writer.write_prompt(run_dir, Path(f"turn_prompt_{ti}_{sha256_text(ex['qid'])[:8]}.txt"), prompt_text)
                turns_schema.append({
                    'turn_index': ti,
                    'prompt_id': t.get('template') or 'base',
                    'prompt_text_ref': str(prompt_ref) if prompt_ref else '',
                    'output_sha256': sha256_text(t.get('answer','')),
                    'learner_output_ref': str(ref_path),
                    'evaluator_feedback': t.get('execution_details', {}),
                    'confidence': t.get('self_conf', None),
                    'normalized_answer': None if is_he else t.get('answer'),
                    'exec_result': t.get('execution_details', {}) if is_he else None,
                    'accuracy': t.get('accuracy', 0),  # Add accuracy field
                    'response_text': t.get('response_text', ''),  # Add response_text field
                })
            items.append({
                'id': ex['qid'],
                'question': ex['question'],
                'reference': ex['reference'],
                'turns': turns_schema,
                'final': {
                    'predicted': ex['turns'][-1].get('answer',''),
                    'correct': bool(ex['final_accuracy']),
                    'error_taxonomy': None
                }
            })

        # Metrics with CI
        accs = [float(x.get('final_accuracy',0)) for x in traces]
        mean, lo, hi = mean_ci95(accs, reps=1000, rng_seed=0)
        metrics = {
            'accuracy_mean': mean,
            'ci95': [lo, hi],
            'n': len(accs),
            'seeds': seeds,
        }
        writer.write_metrics(run_dir, metrics)
        writer.write_traces(run_dir, {'meta': asdict(meta), 'items': items})
        
        # NEW: Generate structured traces in desired format
        try:
            print("🔧 Generating structured trace outputs...")
            
            # Generate individual problem trace files
            structured_files = []
            for trace in traces:
                problem_file = writer.write_structured_problem_trace(
                    run_dir, trace['qid'], trace['turns']
                )
                structured_files.append(str(problem_file))
                
            # Generate flat JSON results with automatic dataset type detection
            flat_json_file = writer.write_flat_json_results(run_dir, traces, "unknown")
            
            print(f"✅ Structured traces generated:")
            print(f"  - Problem trace files: {len(structured_files)} files")
            print(f"  - Flat JSON results: {flat_json_file}")
            
            # Add structured trace info to output
            out['structured_traces'] = {
                'problem_files': structured_files,
                'flat_json': str(flat_json_file),
                'format': 'desired_paper_format'
            }
            
        except Exception as e:
            print(f"⚠️ Structured trace generation failed: {e}")
            # Don't fail the run if structured traces fail
    except Exception as _e:
        # Do not fail the run if writer errors; proceed silently (logged to stdout)
        print(f"WARN: tracing writer failed: {_e}")

    # Finalize experiment using unified handler
    final_results = multi_turn_handler.finalize_experiment(traces)
    out.update(final_results)
    out["summary"] = {**out.get("summary", {}), "items": len(traces), "failed_items": error_count}
    
    # Close the trace logger
    logger.close()
    
    # Enhanced trace formatting and CSV output
    try:
        print("🔧 Creating enhanced trace formatting and CSV outputs...")
        
        # Create enhanced trace formatter
        enhanced_formatter = EnhancedTraceFormatter()
        traces_file = str(run_dir / "traces.json")
        
        if Path(traces_file).exists():
            # Format enhanced traces
            enhanced_outputs = enhanced_formatter.format_experiment_traces(traces_file, experiment_id)
            print(f"✅ Enhanced traces created: {len(enhanced_outputs)} outputs")
            
            # Create CSV outputs
            csv_formatter = CSVOutputFormatter()
            final_answers_csv = csv_formatter.create_final_answers_csv(traces_file, experiment_id)
            multi_turn_csv = csv_formatter.create_multi_turn_accuracy_csv(traces_file, experiment_id)
            summary_csv = csv_formatter.create_summary_metrics_csv(traces_file, experiment_id)
            
            print(f"✅ CSV outputs created:")
            print(f"  - Final answers: {final_answers_csv}")
            print(f"  - Multi-turn accuracy: {multi_turn_csv}")
            print(f"  - Summary metrics: {summary_csv}")
            
            # Add CSV paths to output
            out['enhanced_traces'] = enhanced_outputs
            out['csv_outputs'] = {
                'final_answers': final_answers_csv,
                'multi_turn_accuracy': multi_turn_csv,
                'summary_metrics': summary_csv
            }
        else:
            print("⚠️ No traces.jsonl found for enhanced formatting")
            
    except Exception as e:
        print(f"⚠️ Enhanced formatting failed: {e}")
        # Don't fail the run if formatting fails
    
    return out
