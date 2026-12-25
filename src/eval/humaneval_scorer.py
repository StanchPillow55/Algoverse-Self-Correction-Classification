#!/usr/bin/env python3
"""
HumanEval scorer for code generation tasks.
Uses sandboxed execution to validate candidate solutions.
"""
import os
from typing import Dict, Any
from .code_executor import execute_code_safely, demo_execute_code
from .solution_extractor import extract_solution, prompt_context


def score_humaneval_candidate(
    task: Dict[str, Any], 
    candidate_response: str,
    use_demo_mode: bool = None
) -> Dict[str, Any]:
    """
    Score a candidate solution for a HumanEval task.
    
    Args:
        task: HumanEval task dictionary with qid, question, reference, test, entry_point
        candidate_response: Model's response containing the solution
        use_demo_mode: If True, use demo execution; if None, check DEMO_MODE env var
    
    Returns:
        Dictionary with scoring results:
        - passed: bool, whether solution passed all tests
        - passed_count: int, number of tests passed
        - total_count: int, total number of tests
        - execution_result: dict, detailed execution results
        - extracted_function: str, the extracted function code
        - error: str, any error that occurred
    """
    if use_demo_mode is None:
        use_demo_mode = os.getenv('DEMO_MODE', '0') == '1'
    
    result = {
        'passed': False,
        'passed_count': 0,
        'total_count': 0,
        'execution_result': {},
        'extracted_function': '',
        'error': ''
    }
    
    try:
        # Extract the function from the response
        # Handle both 'question' and 'prompt' fields
        prompt = task.get('question', task.get('prompt', ''))
        extracted_function = extract_solution(candidate_response, task['entry_point'], prompt)
        result['extracted_function'] = extracted_function or ''
        
        if not extracted_function:
            result['error'] = 'No function code could be extracted from response'
            return result
        
        # Execute the code
        if use_demo_mode:
            execution_result = demo_execute_code(
                extracted_function, 
                task['test'], 
                task['entry_point']
            )
        else:
            execution_result = execute_code_safely(
                extracted_function,
                task['test'],
                task['entry_point'],
                context_code=prompt_context(prompt, task['entry_point'])
            )
        
        result['execution_result'] = execution_result
        result['passed'] = execution_result['passed']
        result['passed_count'] = execution_result['passed_count']
        result['total_count'] = execution_result['total_count']
        
        # Propagate structured error info
        if execution_result.get('error'):
            result['error'] = execution_result['error']
            if 'error_type' in execution_result:
                result['error_type'] = execution_result.get('error_type')
            if 'traceback_excerpt' in execution_result:
                result['traceback_excerpt'] = execution_result.get('traceback_excerpt')
            if 'failing_location' in execution_result:
                result['failing_location'] = execution_result.get('failing_location')
    
    except Exception as e:
        result['error'] = f'Scoring error: {str(e)}'
    
    return result


def humaneval_accuracy_metric(
    predictions: list, 
    references: list, 
    tasks: list
) -> Dict[str, float]:
    """
    Calculate pass@1 accuracy for HumanEval predictions.
    
    Args:
        predictions: List of model predictions/responses
        references: List of reference solutions (not used in HumanEval scoring)
        tasks: List of HumanEval task dictionaries
    
    Returns:
        Dictionary with accuracy metrics
    """
    if len(predictions) != len(tasks):
        raise ValueError(f"Mismatch: {len(predictions)} predictions vs {len(tasks)} tasks")
    
    total_tasks = len(tasks)
    passed_tasks = 0
    total_tests = 0
    passed_tests = 0
    
    for pred, task in zip(predictions, tasks):
        score_result = score_humaneval_candidate(task, pred)
        
        if score_result['passed']:
            passed_tasks += 1
        
        total_tests += score_result['total_count']
        passed_tests += score_result['passed_count']
    
    pass_at_1 = passed_tasks / total_tasks if total_tasks > 0 else 0.0
    test_accuracy = passed_tests / total_tests if total_tests > 0 else 0.0
    
    return {
        'pass@1': pass_at_1,
        'test_accuracy': test_accuracy,
        'tasks_passed': passed_tasks,
        'total_tasks': total_tasks,
        'tests_passed': passed_tests,
        'total_tests': total_tests
    }


if __name__ == "__main__":
    # Test the scorer
    from ..data.humaneval_loader import create_demo_humaneval_data
    
    demo_data = create_demo_humaneval_data()
    test_task = demo_data[0]  # has_close_elements task
    
    # Test with a correct solution
    correct_response = '''def has_close_elements(numbers, threshold):
    for i in range(len(numbers)):
        for j in range(len(numbers)):
            if i != j:
                if abs(numbers[i] - numbers[j]) < threshold:
                    return True
    return False'''
    
    print("Testing HumanEval scorer...")
    result = score_humaneval_candidate(test_task, correct_response, use_demo_mode=True)
    print(f"Correct solution result: {result}")
    
    # Test with an incorrect solution
    incorrect_response = '''def has_close_elements(numbers, threshold):
    return True  # Always return True - incorrect'''
    
    result2 = score_humaneval_candidate(test_task, incorrect_response, use_demo_mode=True)
    print(f"Incorrect solution result: {result2}")
