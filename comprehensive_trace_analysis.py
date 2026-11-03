#!/usr/bin/env python3
"""
Comprehensive Trace Analysis Script
Analyzes all completed experiment traces to validate proper responses,
identify successful/unsuccessful traces, and organize by model and dataset.
"""

import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any
import sys

# Configuration for completed experiments based on the task
COMPLETED_EXPERIMENTS = {
    "GSM8K": [
        "gpt-4o-mini", "gpt-4o", "claude-3-haiku-20240307", 
        "claude-3-5-sonnet-20241022", "claude-3-opus-20240229", 
        "meta-llama-3-70b", "gpt-4"
    ],
    "HumanEval": [
        "gpt-4o", "claude-3-haiku-20240307", 
        "claude-3-5-sonnet-20241022", "gpt-4o-mini"
    ],
    "SuperGLUE": [
        "gpt-4o-mini", "gpt-4o", "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20241022", "claude-3-opus-20240229", 
        "gpt-4", "meta-llama-3-70b"
    ],
    "ToolQA": [
        "gpt-4o-mini", "claude-3-haiku-20240307", 
        "claude-3-5-sonnet-20241022"
    ],
    "MathBench": [
        "gpt-4o-mini", "gpt-4o", "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20241022", "claude-3-opus-20240229",
        "gpt-4", "meta-llama-3-70b"
    ]
}

# Map dataset names to their variations in filenames
DATASET_PATTERNS = {
    "GSM8K": ["gsm8k", "gsm-8k"],
    "HumanEval": ["humaneval"],
    "SuperGLUE": ["superglue"],
    "ToolQA": ["toolqa"],
    "MathBench": ["mathbench"]
}

# Model name mappings
MODEL_MAPPINGS = {
    "gpt-4o-mini": ["gpt-4o-mini"],
    "gpt-4o": ["gpt-4o"],
    "gpt-4": ["gpt-4", "gpt4"],
    "claude-3-haiku-20240307": ["claude-haiku", "claude-3-haiku"],
    "claude-3-5-sonnet-20241022": ["claude-sonnet", "claude-3-5-sonnet", "claude-3-sonnet"],
    "claude-3-opus-20240229": ["claude-opus", "claude-3-opus"],
    "meta-llama-3-70b": ["llama-70b", "meta-llama-3-70b", "llama70b"]
}


def find_trace_files(base_dir: str) -> List[Path]:
    """Find all trace JSON files in the directory structure."""
    trace_files = []
    base_path = Path(base_dir)
    
    # Search patterns
    patterns = ["*traces*.json", "*_traces.json"]
    
    for pattern in patterns:
        trace_files.extend(base_path.rglob(pattern))
    
    return list(set(trace_files))  # Remove duplicates


def identify_experiment(filepath: Path) -> Dict[str, str]:
    """Identify the dataset and model from filepath."""
    filename = filepath.name.lower()
    parent_dir = filepath.parent.name.lower()
    
    result = {"dataset": None, "model": None, "filepath": str(filepath)}
    
    # Identify dataset
    for dataset, patterns in DATASET_PATTERNS.items():
        if any(p in filename or p in parent_dir for p in patterns):
            result["dataset"] = dataset
            break
    
    # Identify model
    for model, variations in MODEL_MAPPINGS.items():
        if any(v in filename or v in parent_dir for v in variations):
            result["model"] = model
            break
    
    return result


def analyze_trace(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze a single trace for completeness and validity."""
    analysis = {
        "has_question": False,
        "has_turns": False,
        "has_final_answer": False,
        "has_feedback": False,
        "num_turns": 0,
        "is_complete": False,
        "issues": [],
        "final_accuracy": None
    }
    
    # Check basic fields
    if "question" in trace and trace["question"]:
        analysis["has_question"] = True
    else:
        analysis["issues"].append("Missing or empty question")
    
    if "turns" in trace:
        analysis["has_turns"] = True
        analysis["num_turns"] = len(trace["turns"])
        
        if analysis["num_turns"] == 0:
            analysis["issues"].append("Empty turns list")
        else:
            # Check first turn for response
            first_turn = trace["turns"][0]
            if ("response" in first_turn and first_turn["response"]) or \
               ("response_text" in first_turn and first_turn["response_text"]) or \
               ("answer" in first_turn and first_turn["answer"]):
                analysis["has_final_answer"] = True
            else:
                analysis["issues"].append("First turn missing response")
            
            # Check for feedback in subsequent turns
            if analysis["num_turns"] > 1:
                for i, turn in enumerate(trace["turns"][1:], 1):
                    if "feedback" in turn or "critique" in turn:
                        analysis["has_feedback"] = True
                        break
    else:
        analysis["issues"].append("Missing turns field")
    
    # Check final accuracy
    if "final_accuracy" in trace:
        analysis["final_accuracy"] = trace["final_accuracy"]
    
    # Check reference answer
    if "reference" not in trace or not trace["reference"]:
        analysis["issues"].append("Missing reference answer")
    
    # Mark as complete if has essential elements
    analysis["is_complete"] = (
        analysis["has_question"] and 
        analysis["has_turns"] and 
        analysis["num_turns"] > 0 and
        len(analysis["issues"]) == 0
    )
    
    return analysis


def analyze_trace_file(filepath: Path) -> Dict[str, Any]:
    """Analyze a complete trace file."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        result = {
            "filepath": str(filepath),
            "total_traces": 0,
            "successful_traces": 0,
            "unsuccessful_traces": 0,
            "incomplete_traces": 0,
            "accuracy": None,
            "issues": [],
            "sample_successful": [],
            "sample_unsuccessful": []
        }
        
        # Handle different trace file formats
        traces = []
        if isinstance(data, dict):
            if "traces" in data:
                traces = data["traces"]
                if "summary" in data:
                    if "final_accuracy_mean" in data["summary"]:
                        result["accuracy"] = data["summary"]["final_accuracy_mean"]
            elif "results" in data:
                traces = data["results"]
        elif isinstance(data, list):
            traces = data
        
        result["total_traces"] = len(traces)
        
        if result["total_traces"] == 0:
            result["issues"].append("No traces found in file")
            return result
        
        # Analyze each trace
        for i, trace in enumerate(traces):
            analysis = analyze_trace(trace)
            
            if analysis["is_complete"]:
                if analysis["final_accuracy"] == 1.0:
                    result["successful_traces"] += 1
                    if len(result["sample_successful"]) < 3:
                        result["sample_successful"].append({
                            "index": i,
                            "qid": trace.get("qid", i),
                            "num_turns": analysis["num_turns"],
                            "has_feedback": analysis["has_feedback"]
                        })
                else:
                    result["unsuccessful_traces"] += 1
                    if len(result["sample_unsuccessful"]) < 3:
                        result["sample_unsuccessful"].append({
                            "index": i,
                            "qid": trace.get("qid", i),
                            "num_turns": analysis["num_turns"],
                            "has_feedback": analysis["has_feedback"],
                            "issues": analysis["issues"]
                        })
            else:
                result["incomplete_traces"] += 1
                if len(result["sample_unsuccessful"]) < 3:
                    result["sample_unsuccessful"].append({
                        "index": i,
                        "qid": trace.get("qid", i),
                        "issues": analysis["issues"]
                    })
        
        # Calculate accuracy if not already available
        if result["accuracy"] is None and result["total_traces"] > 0:
            result["accuracy"] = result["successful_traces"] / result["total_traces"]
        
        return result
        
    except json.JSONDecodeError as e:
        return {
            "filepath": str(filepath),
            "issues": [f"JSON decode error: {str(e)}"],
            "total_traces": 0
        }
    except Exception as e:
        return {
            "filepath": str(filepath),
            "issues": [f"Error: {str(e)}"],
            "total_traces": 0
        }


def main():
    base_dir = "/Users/bradleyharaguchi/Algoverse-Self-Correction-Classification"
    
    print("=" * 80)
    print("COMPREHENSIVE TRACE ANALYSIS - COMPLETED EXPERIMENTS")
    print("=" * 80)
    print()
    
    # Find all trace files
    print("Finding trace files...")
    trace_files = find_trace_files(base_dir)
    print(f"Found {len(trace_files)} trace files\n")
    
    # Organize by experiment
    experiments = defaultdict(lambda: defaultdict(list))
    
    for filepath in trace_files:
        exp_info = identify_experiment(filepath)
        if exp_info["dataset"] and exp_info["model"]:
            # Check if this is a completed experiment
            if exp_info["model"] in COMPLETED_EXPERIMENTS.get(exp_info["dataset"], []):
                experiments[exp_info["dataset"]][exp_info["model"]].append(filepath)
    
    # Analyze each experiment
    all_results = []
    
    for dataset in sorted(COMPLETED_EXPERIMENTS.keys()):
        print(f"\n{'=' * 80}")
        print(f"DATASET: {dataset}")
        print(f"{'=' * 80}")
        
        completed_models = COMPLETED_EXPERIMENTS[dataset]
        found_models = list(experiments[dataset].keys())
        
        print(f"\nCompleted: {len(found_models)}/{len(completed_models)} models")
        print(f"Expected: {', '.join(completed_models)}")
        print(f"Found: {', '.join(found_models) if found_models else 'None'}")
        
        for model in sorted(found_models):
            print(f"\n{'-' * 80}")
            print(f"Model: {model}")
            print(f"{'-' * 80}")
            
            trace_paths = experiments[dataset][model]
            print(f"Trace files found: {len(trace_paths)}")
            
            for filepath in trace_paths:
                print(f"\n  Analyzing: {filepath.name}")
                result = analyze_trace_file(filepath)
                result["dataset"] = dataset
                result["model"] = model
                all_results.append(result)
                
                print(f"    Total traces: {result['total_traces']}")
                print(f"    Successful: {result['successful_traces']} ({result['successful_traces']/max(result['total_traces'],1)*100:.1f}%)")
                print(f"    Unsuccessful: {result['unsuccessful_traces']} ({result['unsuccessful_traces']/max(result['total_traces'],1)*100:.1f}%)")
                print(f"    Incomplete: {result['incomplete_traces']}")
                if result['accuracy'] is not None:
                    print(f"    Accuracy: {result['accuracy']:.4f}")
                
                if result['issues']:
                    print(f"    Issues: {', '.join(result['issues'])}")
                
                if result['sample_successful']:
                    print(f"    Sample successful traces: {[s['qid'] for s in result['sample_successful']]}")
                if result['sample_unsuccessful']:
                    print(f"    Sample unsuccessful traces: {[s['qid'] for s in result['sample_unsuccessful']]}")
    
    # Generate summary report
    print(f"\n\n{'=' * 80}")
    print("SUMMARY REPORT")
    print(f"{'=' * 80}\n")
    
    dataset_summary = defaultdict(lambda: {"total": 0, "completed": 0, "files": 0})
    
    for result in all_results:
        dataset = result["dataset"]
        dataset_summary[dataset]["total"] = len(COMPLETED_EXPERIMENTS[dataset])
        dataset_summary[dataset]["completed"] += 1
        dataset_summary[dataset]["files"] += 1
    
    print("Progress by Dataset:")
    for dataset in sorted(COMPLETED_EXPERIMENTS.keys()):
        stats = dataset_summary[dataset]
        pct = stats["completed"] / stats["total"] * 100 if stats["total"] > 0 else 0
        status = "✅" if stats["completed"] == stats["total"] else "⚠️"
        print(f"  {status} {dataset}: {stats['completed']}/{stats['total']} ({pct:.0f}%) - {stats['files']} trace files")
    
    print(f"\n\nTotal experiments analyzed: {len(all_results)}")
    
    # Save detailed results
    output_file = Path(base_dir) / "trace_analysis_detailed_report.json"
    with open(output_file, 'w') as f:
        json.dump({
            "summary": {
                "total_trace_files": len(all_results),
                "datasets": dict(dataset_summary)
            },
            "detailed_results": all_results
        }, f, indent=2)
    
    print(f"\nDetailed report saved to: {output_file}")
    
    # Generate configuration analysis
    print(f"\n\n{'=' * 80}")
    print("CONFIGURATION ANALYSIS")
    print(f"{'=' * 80}\n")
    
    configs = defaultdict(list)
    for result in all_results:
        key = f"{result['dataset']}_{result['model']}"
        configs[key].append({
            "file": Path(result['filepath']).name,
            "total_traces": result['total_traces'],
            "accuracy": result['accuracy'],
            "successful": result['successful_traces'],
            "unsuccessful": result['unsuccessful_traces']
        })
    
    for key in sorted(configs.keys()):
        dataset, model = key.split("_", 1)
        print(f"\n{dataset} - {model}:")
        for config in configs[key]:
            print(f"  File: {config['file']}")
            print(f"    Traces: {config['total_traces']}, Accuracy: {config['accuracy']:.4f if config['accuracy'] else 'N/A'}")
            print(f"    Success: {config['successful']}, Fail: {config['unsuccessful']}")


if __name__ == "__main__":
    main()
