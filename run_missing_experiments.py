#!/usr/bin/env python3
"""
Run Missing Experiments - Claude and GPT Only
Priority: HumanEval (44% complete) and ToolQA (33% complete)
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
import subprocess

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Experiment configuration
MISSING_EXPERIMENTS = {
    "humaneval": {
        "missing_models": ["claude-opus", "gpt-4"],
        "dataset_file": "data/cache/humaneval.jsonl",  # Will be downloaded if missing
        "expected_samples": 164,
        "priority": 1  # High priority - only 44% complete
    },
    "toolqa": {
        "missing_models": ["claude-opus", "gpt-4o", "gpt-4"],
        "dataset_file": "datasets/toolqa_deterministic_500.csv",
        "expected_samples": 500,
        "priority": 1  # High priority - only 33% complete
    }
}

# Model mappings
MODEL_NAMES = {
    "claude-opus": "claude-3-opus-20240229",
    "claude-sonnet": "claude-3-5-sonnet-20241022",
    "claude-haiku": "claude-3-haiku-20240307",
    "gpt-4": "gpt-4",
    "gpt-4o": "gpt-4o-2024-08-06",
    "gpt-4o-mini": "gpt-4o-mini"
}

def check_api_keys():
    """Verify API keys are configured."""
    from dotenv import load_dotenv
    load_dotenv()
    
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not openai_key:
        print("❌ OPENAI_API_KEY not found in environment")
        return False
    if not anthropic_key:
        print("❌ ANTHROPIC_API_KEY not found in environment")
        return False
    
    print("✅ Both API keys found")
    return True

def check_dataset_exists(dataset_name: str, dataset_file: str) -> bool:
    """Check if dataset file exists."""
    file_path = Path(dataset_file)
    if file_path.exists():
        print(f"✅ Dataset found: {dataset_file}")
        return True
    else:
        print(f"⚠️  Dataset not found: {dataset_file}")
        
        # Try to download HumanEval if missing
        if dataset_name == "humaneval":
            print("📥 Attempting to download HumanEval...")
            try:
                from src.data.scaling_datasets import ScalingDatasetManager
                dm = ScalingDatasetManager()
                if dm.download_dataset("humaneval", force=False):
                    print("✅ HumanEval downloaded successfully")
                    return True
            except Exception as e:
                print(f"❌ Failed to download HumanEval: {e}")
        
        return False

def run_humaneval_experiment(model_key: str, dry_run: bool = False):
    """Run HumanEval experiment for a specific model."""
    model_name = MODEL_NAMES[model_key]
    provider = "anthropic" if "claude" in model_key else "openai"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_id = f"humaneval_{model_name}_{timestamp}"
    
    print(f"\n{'='*70}")
    print(f"🚀 EXPERIMENT: {experiment_id}")
    print(f"{'='*70}")
    print(f"  Model: {model_name}")
    print(f"  Provider: {provider}")
    print(f"  Dataset: HumanEval (164 samples)")
    print(f"  Dry Run: {dry_run}")
    
    if dry_run:
        print("  ⏭️  SKIPPING (dry run mode)")
        return True
    
    # Use the full scale study runner
    cmd = [
        "python3",
        "run_full_scale_study.py",
        "--models", model_key,
        "--datasets", "humaneval"
    ]
    
    print(f"\n📝 Command: {' '.join(cmd)}")
    print(f"⏱️  Starting at {datetime.now().isoformat()}\n")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).parent,
            check=True,
            capture_output=False,
            text=True
        )
        
        print(f"\n✅ COMPLETED: {experiment_id}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ FAILED: {experiment_id}")
        print(f"   Error code: {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠️  INTERRUPTED: {experiment_id}")
        raise

def run_toolqa_experiment(model_key: str, dry_run: bool = False):
    """Run ToolQA experiment for a specific model."""
    model_name = MODEL_NAMES[model_key]
    provider = "anthropic" if "claude" in model_key else "openai"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_id = f"toolqa_{model_name}_{timestamp}"
    
    print(f"\n{'='*70}")
    print(f"🚀 EXPERIMENT: {experiment_id}")
    print(f"{'='*70}")
    print(f"  Model: {model_name}")
    print(f"  Provider: {provider}")
    print(f"  Dataset: ToolQA (500 samples)")
    print(f"  Dry Run: {dry_run}")
    
    if dry_run:
        print("  ⏭️  SKIPPING (dry run mode)")
        return True
    
    # Use the ToolQA-specific runner with correct model name format
    # Check what arguments run_toolqa_experiments.py accepts
    cmd = [
        "python3",
        "run_toolqa_experiments.py",
        "--model", model_name,
        "--dataset", "datasets/toolqa_deterministic_500.csv"
    ]
    
    print(f"\n📝 Command: {' '.join(cmd)}")
    print(f"⏱️  Starting at {datetime.now().isoformat()}\n")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).parent,
            check=True,
            capture_output=False,
            text=True
        )
        
        print(f"\n✅ COMPLETED: {experiment_id}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ FAILED: {experiment_id}")
        print(f"   Error code: {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠️  INTERRUPTED: {experiment_id}")
        raise

def main():
    parser = argparse.ArgumentParser(
        description="Run missing Claude and GPT experiments"
    )
    parser.add_argument(
        "--dataset",
        choices=["humaneval", "toolqa", "all"],
        default="all",
        help="Which dataset to run experiments for"
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_NAMES.keys()) + ["all"],
        default="all",
        help="Which model to run (default: all missing models)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be run without actually running"
    )
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip API and dataset checks"
    )
    
    args = parser.parse_args()
    
    print("🎯 MISSING EXPERIMENTS RUNNER")
    print("=" * 70)
    print(f"Priority: HumanEval (44% complete) and ToolQA (33% complete)")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print()
    
    # Check prerequisites
    if not args.skip_checks:
        print("🔍 Checking prerequisites...")
        if not check_api_keys():
            print("\n❌ API keys not configured properly")
            return 1
        print()
    
    # Determine which experiments to run
    datasets_to_run = []
    if args.dataset == "all":
        datasets_to_run = ["humaneval", "toolqa"]
    else:
        datasets_to_run = [args.dataset]
    
    # Check datasets exist
    if not args.skip_checks:
        for dataset in datasets_to_run:
            config = MISSING_EXPERIMENTS[dataset]
            if not check_dataset_exists(dataset, config["dataset_file"]):
                print(f"\n⚠️  Warning: {dataset} dataset not found")
        print()
    
    # Build experiment queue
    experiment_queue = []
    
    for dataset in datasets_to_run:
        config = MISSING_EXPERIMENTS[dataset]
        models_to_run = config["missing_models"]
        
        # Filter by specific model if requested
        if args.model != "all":
            if args.model in models_to_run:
                models_to_run = [args.model]
            else:
                print(f"⚠️  Model {args.model} not needed for {dataset}")
                continue
        
        for model in models_to_run:
            experiment_queue.append((dataset, model, config["priority"]))
    
    # Sort by priority
    experiment_queue.sort(key=lambda x: x[2])
    
    if not experiment_queue:
        print("✨ No experiments to run!")
        return 0
    
    # Display plan
    print(f"📋 EXPERIMENT QUEUE ({len(experiment_queue)} total)")
    print("-" * 70)
    for i, (dataset, model, priority) in enumerate(experiment_queue, 1):
        print(f"  {i}. {dataset:12} × {model:15} (priority: {priority})")
    print()
    
    if args.dry_run:
        print("🏃 DRY RUN MODE - No experiments will actually execute")
        print()
    
    # Run experiments
    results = []
    for i, (dataset, model, _) in enumerate(experiment_queue, 1):
        print(f"\n{'#'*70}")
        print(f"# EXPERIMENT {i}/{len(experiment_queue)}")
        print(f"{'#'*70}")
        
        try:
            if dataset == "humaneval":
                success = run_humaneval_experiment(model, dry_run=args.dry_run)
            elif dataset == "toolqa":
                success = run_toolqa_experiment(model, dry_run=args.dry_run)
            
            results.append({
                "dataset": dataset,
                "model": model,
                "success": success,
                "timestamp": datetime.now().isoformat()
            })
            
            if not args.dry_run and i < len(experiment_queue):
                print(f"\n⏸️  Pausing 10 seconds before next experiment...")
                time.sleep(10)
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            break
    
    # Summary
    print(f"\n\n{'='*70}")
    print("📊 EXPERIMENT SUMMARY")
    print("=" * 70)
    
    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful
    
    print(f"  Total: {len(results)}")
    print(f"  ✅ Successful: {successful}")
    print(f"  ❌ Failed: {failed}")
    print()
    
    if failed > 0:
        print("Failed experiments:")
        for r in results:
            if not r["success"]:
                print(f"  • {r['dataset']} × {r['model']}")
        print()
    
    # Save results
    results_file = Path("experiment_run_results.json")
    with open(results_file, 'w') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "args": vars(args),
            "results": results
        }, f, indent=2)
    
    print(f"📁 Results saved to: {results_file}")
    print()
    
    return 0 if failed == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
