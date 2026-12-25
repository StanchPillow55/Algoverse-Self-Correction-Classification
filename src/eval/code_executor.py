#!/usr/bin/env python3
"""
Sandboxed code executor for HumanEval tasks.
Provides safe execution environment with timeouts and import restrictions.
"""
import ast
import os
import sys
import tempfile
import warnings
import subprocess
import time
import signal
from typing import Dict, Any, Optional
from pathlib import Path


# Modules and builtins that generated code may not use. This stops accidents; it is
# not a sandbox (see docs/harness_sandbox.md).
UNSAFE_MODULES = {
    'os', 'sys', 'subprocess', 'socket', 'urllib', 'requests', 'http',
    'shutil', 'pathlib', 'glob', 'tempfile', 'pickle', 'marshal',
    'importlib', 'ctypes', 'threading', 'multiprocessing', 'asyncio',
    'builtins', 'io'
}
UNSAFE_CALLS = {
    'exec', 'compile', '__import__', 'open', 'file', 'input', 'raw_input',
    'getattr', 'setattr', 'delattr', 'globals', 'locals', 'vars'
}
# As methods, compile (re.compile) and eval on other objects are common and harmless.
UNSAFE_METHODS = {'exec', 'eval', '__import__', 'open'}


def check_code_safety(code: str) -> bool:
    """
    Basic safety check for suspicious imports and calls.

    The code is parsed, so "from math import cos" is not mistaken for "os", nor
    "re.compile(" for the builtin.
    
    Args:
        code: Python code to check
    
    Returns:
        True if code appears safe, False otherwise
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return True  # It cannot run; executing it reports the syntax error.
    
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or '']
        else:
            modules = []
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in UNSAFE_CALLS:
                    return False
                if isinstance(node.func, ast.Attribute) and node.func.attr in UNSAFE_METHODS:
                    return False
        if any(module.split('.')[0] in UNSAFE_MODULES for module in modules):
            return False
    
    return True


# One HumanEval task is normally solved with eval() on an arithmetic expression. The
# tests run with this version, which calculates and does nothing else.
_ARITHMETIC_EVAL = '''
def eval(expression, *_):
    import ast, operator
    operators = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](value(node.operand))
        raise ValueError("only arithmetic is allowed in eval()")
    return value(ast.parse(expression.strip(), mode="eval").body)
'''


def create_test_module(function_code: str, test_code: str, entry_point: str, context_code: str = '') -> str:
    """
    Create a complete Python module for testing.
    
    Args:
        function_code: The candidate function implementation
        test_code: The test code to validate the function
        entry_point: The function name being tested
        context_code: Imports and helpers that the task provides
    
    Returns:
        Complete Python module as a string
    """
    module_template = '''
# Generated test module for HumanEval
import sys
import time
import traceback

{arithmetic_eval}
# Provided by the task
{context_code}

# Candidate implementation
{function_code}

# Test code
{test_code}

# Main execution
if __name__ == "__main__":
    try:
        check({entry_point})
        print("PASS: All tests passed")
        sys.exit(0)
    except AssertionError:
        tb = traceback.format_exc(limit=3)
        # Include a tag the harness can grep for, with a brief traceback excerpt
        print("FAIL_ASSERTION:")
        print("\\n".join(tb.strip().splitlines()[-3:]))
        sys.exit(2)
    except SyntaxError:
        tb = traceback.format_exc(limit=1)
        print("FAIL_SYNTAX:")
        print(tb.strip().splitlines()[-1])
        sys.exit(3)
    except Exception:
        tb = traceback.format_exc(limit=3)
        print("FAIL_RUNTIME:")
        print("\\n".join(tb.strip().splitlines()[-3:]))
        sys.exit(4)
'''.format(arithmetic_eval=_ARITHMETIC_EVAL, context_code=context_code, function_code=function_code,
           test_code=test_code, entry_point=entry_point)
    
    return module_template


def execute_code_safely(
    function_code: str,
    test_code: str,
    entry_point: str,
    timeout: float = 10.0,
    context_code: str = ''
) -> Dict[str, Any]:
    """
    Execute code in a sandboxed environment with safety checks.
    
    Args:
        function_code: The candidate function implementation
        test_code: Test code to validate the function
        entry_point: Function name being tested
        timeout: Maximum execution time in seconds
        context_code: Imports and helpers that the task provides, placed before the candidate
    
    Returns:
        Dictionary with execution results:
        - passed: bool, whether all tests passed
        - passed_count: int, number of tests passed (estimated)
        - total_count: int, total number of tests (estimated)
        - stdout: str, standard output
        - stderr: str, standard error
        - runtime_ms: float, execution time in milliseconds
        - error: str, any error that occurred
    """
    start_time = time.time()
    
    result = {
        'passed': False,
        'passed_count': 0,
        'total_count': 0,
        'stdout': '',
        'stderr': '',
        'runtime_ms': 0.0,
        'error': '',
        'error_type': '',
        'traceback_excerpt': '',
        'failing_location': ''
    }
    
    # Basic safety check
    if not check_code_safety(function_code):
        result['error'] = 'Code failed safety check - potentially unsafe patterns detected'
        result['error_type'] = 'blocked'
        return result
    
    if not check_code_safety(test_code):
        result['error'] = 'Test code failed safety check - potentially unsafe patterns detected'
        return result
    
    # Create temporary directory for execution
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # Create the test module
            module_content = create_test_module(function_code, test_code, entry_point, context_code)
            module_path = Path(temp_dir) / 'test_module.py'
            
            with open(module_path, 'w', encoding='utf-8') as f:
                f.write(module_content)
            
            # Execute in subprocess with timeout
            env = os.environ.copy()
            # Limit Python path to temp directory
            env['PYTHONPATH'] = temp_dir
            
            process = subprocess.Popen(
                [sys.executable, str(module_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=temp_dir,
                env=env,
                text=True
            )
            
            try:
                stdout, stderr = process.communicate(timeout=timeout)
                return_code = process.returncode
                
                execution_time = time.time() - start_time
                result['runtime_ms'] = execution_time * 1000
                result['stdout'] = stdout
                result['stderr'] = stderr
                
                # Parse results
                if return_code == 0 and 'PASS' in stdout:
                    result['passed'] = True
                    # Estimate test count from assertions in test code
                    result['total_count'] = test_code.count('assert ')
                    result['passed_count'] = result['total_count']  # All passed if exit code 0
                else:
                    result['passed'] = False
                    result['total_count'] = test_code.count('assert ')
                    result['passed_count'] = 0  # None passed if any failed
                    # Error classification based on tagged output and return codes
                    out = stdout or ''
                    err = stderr or ''
                    if 'FAIL_SYNTAX:' in out or return_code == 3 or 'SyntaxError' in err:
                        result['error_type'] = 'compile_error'
                    elif 'FAIL_ASSERTION:' in out or return_code == 2:
                        result['error_type'] = 'wrong_answer'
                    elif 'FAIL_RUNTIME:' in out or return_code == 4:
                        result['error_type'] = 'runtime_error'
                    else:
                        result['error_type'] = 'unknown_error'
                    # Extract brief traceback excerpt from stdout tags or stderr
                    excerpt = ''
                    for tag in ('FAIL_SYNTAX:', 'FAIL_ASSERTION:', 'FAIL_RUNTIME:'):
                        if tag in out:
                            excerpt = out.split(tag,1)[1].strip()
                            break
                    if not excerpt and err:
                        excerpt = err.strip()
                    result['traceback_excerpt'] = excerpt.splitlines()[-1] if excerpt else ''
                    # Failing location: best-effort from traceback last line
                    result['failing_location'] = result['traceback_excerpt']
                    result['error'] = (stderr or out).strip()
                
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                result['error'] = f'Code execution timed out after {timeout} seconds'
                result['error_type'] = 'timeout'
                result['runtime_ms'] = timeout * 1000
        
        except Exception as e:
            result['error'] = f'Execution error: {str(e)}'
            result['runtime_ms'] = (time.time() - start_time) * 1000
    
    return result


def demo_execute_code(
    function_code: str,
    test_code: str,
    entry_point: str
) -> Dict[str, Any]:
    """
    Demo/mock execution for testing without actual code execution.
    Returns simulated results for demonstration purposes.
    
    Args:
        function_code: The candidate function implementation
        test_code: Test code to validate the function
        entry_point: Function name being tested
    
    Returns:
        Simulated execution results
    """
    # Simple heuristic: if function_code looks reasonable, simulate success
    # This is just for demo mode validation
    
    passed = True
    error = ""
    
    # Basic checks
    if not function_code.strip():
        passed = False
        error = "Empty function code"
    elif 'pass' in function_code and len(function_code.strip()) < 20:
        passed = False
        error = "Function appears to be just a pass statement"
    elif 'TODO' in function_code or 'NotImplemented' in function_code:
        passed = False
        error = "Function not implemented"
    
    # Estimate test count
    total_count = max(1, test_code.count('assert '))
    passed_count = total_count if passed else 0
    
    return {
        'passed': passed,
        'passed_count': passed_count,
        'total_count': total_count,
        'stdout': 'PASS: All tests passed' if passed else 'FAIL: Tests failed',
        'stderr': '',
        'runtime_ms': 50.0,  # Simulated runtime
        'error': error
    }


if __name__ == "__main__":
    # Test the executor
    test_function = '''def has_close_elements(numbers, threshold):
    for i in range(len(numbers)):
        for j in range(len(numbers)):
            if i != j:
                if abs(numbers[i] - numbers[j]) < threshold:
                    return True
    return False'''
    
    test_code = '''
def check(candidate):
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False
    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True
'''
    
    print("Testing code executor...")
    result = execute_code_safely(test_function, test_code, "has_close_elements")
    print(f"Result: {result}")
