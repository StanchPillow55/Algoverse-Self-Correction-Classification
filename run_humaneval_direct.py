#!/usr/bin/env python3
"""
Direct HumanEval experiment runner - bypasses cost confirmation
Runs Claude-Opus and GPT-4 on HumanEval dataset
"""

import sys
import os
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from run_full_scale_study import FullScaleStudyRunner

def main():
    print("🚀 Starting HumanEval Experiments (Direct Mode)")
    print("=" * 70)
    print("  Models: claude-opus, gpt-4")
    print("  Dataset: humaneval (164 samples)")
    print("  Cost confirmation: BYPASSED (user pre-approved)")
    print()
    
    # Create runner
    runner = FullScaleStudyRunner(output_dir="full_scale_study_results")
    
    # Download datasets
    print("📥 Downloading datasets...")
    if not runner.download_all_datasets():
        print("❌ Failed to download datasets")
        return 1
    
    # Run experiments directly without confirmation
    print("\n🔬 RUNNING EXPERIMENTS...")
    print("=" * 70)
    
    # Experiment 1: Claude-Opus × HumanEval
    print("\n[1/2] claude-opus × humaneval")
    result1 = runner.run_single_experiment(
        model_key="claude-opus",
        dataset_name="humaneval",
        dataset_config=runner.datasets["humaneval"],
        dry_run=False
    )
    runner.results["experiments"].append(result1)
    runner.save_results()
    
    if result1["status"] == "completed":
        print("✅ Claude-Opus completed successfully")
    else:
        print(f"❌ Claude-Opus failed: {result1.get('error', 'Unknown error')}")
    
    # Small delay between experiments
    import time
    print("\n⏸️  Pausing 10 seconds...")
    time.sleep(10)
    
    # Experiment 2: GPT-4 × HumanEval
    print("\n[2/2] gpt-4 × humaneval")
    result2 = runner.run_single_experiment(
        model_key="gpt-4",
        dataset_name="humaneval",
        dataset_config=runner.datasets["humaneval"],
        dry_run=False
    )
    runner.results["experiments"].append(result2)
    runner.save_results()
    
    if result2["status"] == "completed":
        print("✅ GPT-4 completed successfully")
    else:
        print(f"❌ GPT-4 failed: {result2.get('error', 'Unknown error')}")
    
    # Final summary
    print("\n" + "=" * 70)
    print("📊 EXPERIMENT SUMMARY")
    print("=" * 70)
    
    completed = sum(1 for r in [result1, result2] if r["status"] == "completed")
    failed = 2 - completed
    
    print(f"  Total: 2")
    print(f"  ✅ Completed: {completed}")
    print(f"  ❌ Failed: {failed}")
    
    if completed > 0:
        print("\n✅ At least one experiment completed successfully!")
        print(f"📁 Results saved to: full_scale_study_results/")
        return 0
    else:
        print("\n❌ All experiments failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())
