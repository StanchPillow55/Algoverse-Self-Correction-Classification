#!/usr/bin/env python3
"""
Monitor ongoing experiments
"""

import json
import sys
from pathlib import Path
from datetime import datetime

def main():
    results_dir = Path("full_scale_study_results")
    
    print("🔍 EXPERIMENT MONITOR")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Results directory: {results_dir}")
    print()
    
    # Check if results file exists
    results_file = results_dir / "full_scale_study_results.json"
    
    if not results_file.exists():
        print("⚠️  No results file found yet")
        print("   Experiments may still be initializing...")
        return
    
    # Load results
    try:
        with open(results_file) as f:
            results = json.load(f)
    except json.JSONDecodeError:
        print("❌ Results file is corrupted or incomplete")
        return
    
    # Display experiment status
    experiments = results.get("experiments", [])
    
    if not experiments:
        print("⚠️  No experiments recorded yet")
        return
    
    print(f"📊 EXPERIMENTS STATUS ({len(experiments)} total)")
    print("-" * 70)
    
    for i, exp in enumerate(experiments, 1):
        model_key = exp.get("model", {}).get("key", "unknown")
        dataset = exp.get("dataset", {}).get("name", "unknown")
        status = exp.get("status", "unknown")
        
        status_icon = "✅" if status == "completed" else "❌" if status == "failed" else "🔄"
        
        print(f"{i}. {status_icon} {model_key:15} × {dataset:15} [{status}]")
        
        if status == "completed" and "results" in exp:
            summary = exp["results"].get("summary", {})
            accuracy = summary.get("final_accuracy_mean", 0)
            items = summary.get("items", 0)
            print(f"   📊 Accuracy: {accuracy:.3f} | Samples: {items}")
        elif status == "failed":
            error = exp.get("error", "Unknown error")
            print(f"   ⚠️  Error: {error[:60]}...")
    
    print()
    
    # Check for checkpoint files
    checkpoint_files = list(results_dir.glob("*checkpoint*.jsonl"))
    if checkpoint_files:
        print(f"💾 Checkpoint files found: {len(checkpoint_files)}")
        for cp in checkpoint_files[:5]:  # Show first 5
            size = cp.stat().st_size / 1024  # KB
            print(f"   • {cp.name} ({size:.1f} KB)")
    
    print()
    
    # Check trace files
    trace_files = list(results_dir.glob("*traces.json"))
    if trace_files:
        print(f"📝 Trace files found: {len(trace_files)}")
        for tf in trace_files[:5]:  # Show first 5
            size = tf.stat().st_size / 1024 / 1024  # MB
            print(f"   • {tf.name} ({size:.1f} MB)")

if __name__ == "__main__":
    main()
