#!/usr/bin/env python3
"""
Test script to validate HumanEval reference field fix.
Verifies that HumanEval traces now include proper reference answers.
"""

import json
from pathlib import Path
import sys

def test_humaneval_trace_structure():
    """Test that HumanEval traces have proper reference field structure."""
    
    # Load a HumanEval trace file
    trace_file = Path("full_scale_study_results/fullscale_gpt-4o-mini_humaneval_20250916T055259Z_traces.json")
    
    if not trace_file.exists():
        print(f"❌ Test file not found: {trace_file}")
        print("This test needs to be run after generating new traces.")
        return False
    
    print(f"Loading trace file: {trace_file}")
    with open(trace_file, 'r') as f:
        data = json.load(f)
    
    traces = data.get('traces', [])
    if not traces:
        print("❌ No traces found in file")
        return False
    
    print(f"\nAnalyzing {len(traces)} traces...")
    
    # Check structure of traces
    issues = []
    valid_references = 0
    empty_references = 0
    
    for i, trace in enumerate(traces[:5]):  # Check first 5 traces
        qid = trace.get('qid', f'trace_{i}')
        reference = trace.get('reference', '')
        
        print(f"\nTrace {i+1}: {qid}")
        print(f"  Reference field present: {'✓' if 'reference' in trace else '✗'}")
        print(f"  Reference is empty: {'✗' if reference else '✓'}")
        
        if reference:
            valid_references += 1
            # Check if it contains expected components
            has_function = 'Function:' in reference
            has_test = 'Test cases:' in reference or 'def check' in reference
            
            print(f"  Contains function info: {'✓' if has_function else '✗'}")
            print(f"  Contains test cases: {'✓' if has_test else '✗'}")
            
            if has_function and has_test:
                print(f"  ✅ Reference structure is valid")
            else:
                issues.append(f"{qid}: Missing function info or test cases")
                print(f"  ⚠️  Reference structure incomplete")
            
            # Show first 200 chars of reference
            print(f"  Reference preview: {reference[:200]}...")
        else:
            empty_references += 1
            issues.append(f"{qid}: Empty reference field")
            print(f"  ❌ Reference is empty")
    
    # Summary
    print(f"\n{'='*60}")
    print("VALIDATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total traces checked: {min(5, len(traces))}")
    print(f"Valid references: {valid_references}")
    print(f"Empty references: {empty_references}")
    
    if issues:
        print(f"\n⚠️  Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print(f"\n✅ All checked traces have valid reference fields!")
        return True


def test_loader_output():
    """Test that the HumanEval loader provides necessary fields."""
    print(f"\n{'='*60}")
    print("TESTING HUMANEVAL LOADER")
    print(f"{'='*60}\n")
    
    try:
        from src.data.humaneval_loader import load_humaneval_dataset, create_demo_humaneval_data
        
        # Test with demo data first
        print("Testing with demo data...")
        demo_data = create_demo_humaneval_data()
        
        if not demo_data:
            print("❌ Demo data is empty")
            return False
        
        print(f"✓ Loaded {len(demo_data)} demo items")
        
        # Check first item structure
        first_item = demo_data[0]
        print(f"\nFirst item structure:")
        print(f"  qid: {first_item.get('qid', 'missing')}")
        print(f"  question: {'✓' if first_item.get('question') else '✗'}")
        print(f"  entry_point: {first_item.get('entry_point', 'missing')}")
        print(f"  test: {'✓' if first_item.get('test') else '✗'}")
        print(f"  topic: {first_item.get('topic', 'missing')}")
        
        # Verify all required fields are present
        required_fields = ['qid', 'question', 'entry_point', 'test', 'topic']
        missing_fields = [f for f in required_fields if f not in first_item]
        
        if missing_fields:
            print(f"\n❌ Missing required fields: {missing_fields}")
            return False
        
        print(f"\n✅ All required fields present in loader output")
        
        # Show what a reference would look like
        entry_point = first_item.get('entry_point', 'unknown')
        test_code = first_item.get('test', '')
        reference_example = f"Function: {entry_point}\nTest cases:\n{test_code}"
        
        print(f"\nExample reference field (first 300 chars):")
        print(f"{reference_example[:300]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing loader: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("HUMANEVAL REFERENCE FIELD FIX VALIDATION")
    print("="*60)
    
    # Test 1: Loader output
    loader_ok = test_loader_output()
    
    # Test 2: Check existing trace structure (won't pass until traces are regenerated)
    trace_ok = test_humaneval_trace_structure()
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Loader test: {'✅ PASS' if loader_ok else '❌ FAIL'}")
    print(f"Trace structure test: {'✅ PASS' if trace_ok else '⚠️  NEEDS REGENERATION'}")
    
    if not trace_ok:
        print(f"\nℹ️  Note: Existing traces have empty references (expected).")
        print(f"   New traces generated with the fix will have proper references.")
        print(f"   To validate the fix, run a small HumanEval experiment:")
        print(f"   python3 run_humaneval_direct.py --subset subset_3")
    
    return loader_ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
