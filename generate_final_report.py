#!/usr/bin/env python3
"""
Generate Final Comprehensive Report
Organizes trace analysis results by model and dataset, identifies successful/unsuccessful traces,
and organizes fixes by configurations.
"""

import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any

def load_analysis():
    """Load the detailed analysis report."""
    report_file = Path("/Users/bradleyharaguchi/Algoverse-Self-Correction-Classification/trace_analysis_detailed_report.json")
    with open(report_file) as f:
        return json.load(f)

def load_trace_samples(filepath: str, qids: List[str], max_samples: int = 2) -> List[Dict]:
    """Load sample traces from a trace file."""
    try:
        with open(filepath) as f:
            data = json.load(f)
        
        traces = []
        if isinstance(data, dict):
            if "traces" in data:
                traces = data["traces"]
        elif isinstance(data, list):
            traces = data
        
        samples = []
        for trace in traces[:max_samples * 3]:  # Look through first few traces
            if trace.get("qid") in qids or len(samples) < max_samples:
                samples.append({
                    "qid": trace.get("qid", "unknown"),
                    "question": trace.get("question", "")[:200] + "...",
                    "has_turns": len(trace.get("turns", [])),
                    "final_accuracy": trace.get("final_accuracy", 0),
                    "turns_summary": []
                })
                
                for i, turn in enumerate(trace.get("turns", [])[:3]):  # First 3 turns
                    turn_info = {
                        "turn_num": i,
                        "has_answer": bool(turn.get("answer") or turn.get("response_text") or turn.get("response")),
                        "accuracy": turn.get("accuracy", 0),
                        "has_feedback": "feedback" in turn or "critique" in turn,
                    }
                    samples[-1]["turns_summary"].append(turn_info)
                
                if len(samples) >= max_samples:
                    break
        
        return samples
    except Exception as e:
        return []

def main():
    print("=" * 100)
    print("COMPREHENSIVE EXPERIMENT TRACE ANALYSIS REPORT")
    print("=" * 100)
    print()
    
    analysis = load_analysis()
    
    # Organize results by dataset and model
    organized = defaultdict(lambda: defaultdict(list))
    
    for result in analysis["detailed_results"]:
        if result["total_traces"] > 0:  # Only include files with actual traces
            dataset = result["dataset"]
            model = result["model"]
            organized[dataset][model].append(result)
    
    # Generate report by dataset
    all_stats = []
    
    for dataset in sorted(organized.keys()):
        print(f"\n{'=' * 100}")
        print(f"DATASET: {dataset}")
        print(f"{'=' * 100}\n")
        
        models = organized[dataset]
        
        for model in sorted(models.keys()):
            print(f"\n{'-' * 100}")
            print(f"MODEL: {model}")
            print(f"{'-' * 100}\n")
            
            results = models[model]
            
            # Find the main result file (largest trace count)
            main_result = max(results, key=lambda x: x["total_traces"])
            
            print(f"Total Traces: {main_result['total_traces']}")
            print(f"Accuracy: {main_result['accuracy']:.4f} ({main_result['accuracy']*100:.2f}%)")
            print(f"Successful Traces: {main_result['successful_traces']} ({main_result['successful_traces']/main_result['total_traces']*100:.1f}%)")
            print(f"Unsuccessful Traces: {main_result['unsuccessful_traces']} ({main_result['unsuccessful_traces']/main_result['total_traces']*100:.1f}%)")
            print(f"Incomplete Traces: {main_result['incomplete_traces']}")
            
            all_stats.append({
                "dataset": dataset,
                "model": model,
                "total_traces": main_result['total_traces'],
                "accuracy": main_result['accuracy'],
                "successful": main_result['successful_traces'],
                "unsuccessful": main_result['unsuccessful_traces'],
                "incomplete": main_result['incomplete_traces']
            })
            
            # Response validation
            print(f"\nResponse Validation:")
            has_questions = main_result['total_traces'] - main_result['incomplete_traces']
            has_answers = main_result['successful_traces'] + main_result['unsuccessful_traces']
            print(f"  ✓ Questions received: {has_questions}/{main_result['total_traces']} ({has_questions/max(main_result['total_traces'],1)*100:.1f}%)")
            print(f"  ✓ Answers provided: {has_answers}/{main_result['total_traces']} ({has_answers/max(main_result['total_traces'],1)*100:.1f}%)")
            
            if main_result['issues']:
                print(f"\n⚠️  Issues Detected:")
                for issue in set(main_result['issues']):
                    print(f"    - {issue}")
            
            # Sample successful traces
            if main_result['sample_successful']:
                print(f"\n✅ Sample Successful Traces:")
                for sample in main_result['sample_successful'][:3]:
                    print(f"    - QID: {sample['qid']}, Turns: {sample['num_turns']}, Has Feedback: {sample['has_feedback']}")
            
            # Sample unsuccessful traces  
            if main_result['sample_unsuccessful']:
                print(f"\n❌ Sample Unsuccessful Traces:")
                for sample in main_result['sample_unsuccessful'][:3]:
                    qid = sample['qid']
                    turns = sample.get('num_turns', 'N/A')
                    issues = sample.get('issues', [])
                    print(f"    - QID: {qid}, Turns: {turns}")
                    if issues:
                        for issue in issues[:2]:
                            print(f"      Issue: {issue}")
            
            # Configuration details
            print(f"\nConfiguration Files:")
            for i, result in enumerate(results, 1):
                filepath = Path(result['filepath'])
                print(f"  {i}. {filepath.name}")
                print(f"     Path: {filepath.parent}")
                acc = result['accuracy'] if result['accuracy'] is not None else 0
                print(f"     Traces: {result['total_traces']}, Accuracy: {acc:.4f}")
    
    # Summary statistics
    print(f"\n\n{'=' * 100}")
    print("OVERALL SUMMARY")
    print(f"{'=' * 100}\n")
    
    # Group by dataset
    by_dataset = defaultdict(list)
    for stat in all_stats:
        by_dataset[stat['dataset']].append(stat)
    
    print("Completion Status by Dataset:\n")
    print(f"{'Dataset':<15} {'Models':<10} {'Avg Accuracy':<15} {'Total Traces':<15} {'Status'}")
    print("-" * 100)
    
    for dataset in sorted(by_dataset.keys()):
        stats = by_dataset[dataset]
        num_models = len(stats)
        avg_accuracy = sum(s['accuracy'] for s in stats) / len(stats)
        total_traces = sum(s['total_traces'] for s in stats)
        
        # Expected counts from original task
        expected = {
            "GSM8K": 7,
            "HumanEval": 4,
            "SuperGLUE": 7,
            "ToolQA": 3,
            "MathBench": 7
        }
        
        exp_count = expected.get(dataset, 0)
        status = "✅ Complete" if num_models >= exp_count else f"⚠️  {num_models}/{exp_count}"
        
        print(f"{dataset:<15} {num_models:<10} {avg_accuracy:<15.4f} {total_traces:<15} {status}")
    
    # Model performance ranking
    print(f"\n\nTop Performing Models by Dataset:\n")
    
    for dataset in sorted(by_dataset.keys()):
        print(f"\n{dataset}:")
        stats = sorted(by_dataset[dataset], key=lambda x: x['accuracy'], reverse=True)
        for i, stat in enumerate(stats[:5], 1):
            model_short = stat['model'].split('-')[-1] if '-' in stat['model'] else stat['model']
            print(f"  {i}. {stat['model']:<40} Accuracy: {stat['accuracy']:.4f} ({stat['successful']}/{stat['total_traces']} correct)")
    
    # Issues and Recommendations
    print(f"\n\n{'=' * 100}")
    print("ISSUES AND RECOMMENDATIONS")
    print(f"{'=' * 100}\n")
    
    issues_found = defaultdict(list)
    for result in analysis["detailed_results"]:
        if result.get("issues"):
            for issue in result["issues"]:
                issues_found[issue].append(f"{result['dataset']}-{result['model']}")
    
    if issues_found:
        print("Common Issues Detected:\n")
        for issue, occurrences in sorted(issues_found.items(), key=lambda x: len(x[1]), reverse=True):
            print(f"  ⚠️  {issue}")
            print(f"     Affected: {len(occurrences)} configurations")
            if len(occurrences) <= 5:
                for occ in occurrences:
                    print(f"       - {occ}")
            print()
    
    # Configuration recommendations
    print("\nConfiguration Recommendations:\n")
    
    incomplete_configs = []
    zero_accuracy = []
    
    for result in analysis["detailed_results"]:
        if result["total_traces"] > 0:
            if result["incomplete_traces"] > result["total_traces"] * 0.1:
                incomplete_configs.append(f"{result['dataset']}-{result['model']}: {result['incomplete_traces']} incomplete")
            if result.get("accuracy", 0) == 0 and result["total_traces"] > 50:
                zero_accuracy.append(f"{result['dataset']}-{result['model']}")
    
    if incomplete_configs:
        print("  ⚠️  High Incomplete Trace Rate:")
        for config in incomplete_configs[:10]:
            print(f"     - {config}")
        print()
    
    if zero_accuracy:
        print("  ⚠️  Zero Accuracy (potential configuration issues):")
        for config in zero_accuracy[:10]:
            print(f"     - {config}")
        print()
    
    # Save organized summary
    output_file = Path("/Users/bradleyharaguchi/Algoverse-Self-Correction-Classification/trace_analysis_organized_report.json")
    with open(output_file, 'w') as f:
        json.dump({
            "summary_statistics": all_stats,
            "by_dataset": {k: v for k, v in by_dataset.items()},
            "issues": dict(issues_found)
        }, f, indent=2)
    
    print(f"\nOrganized report saved to: {output_file}")
    
    print(f"\n{'=' * 100}")
    print("ANALYSIS COMPLETE")
    print(f"{'=' * 100}\n")

if __name__ == "__main__":
    main()
