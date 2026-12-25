"""Take a Python solution out of a model's response.

The code is read with Python's own parser, not with patterns, so nested functions,
blank lines, type hints and helper functions survive.
"""
import ast
import re
import symtable
import textwrap
import warnings
from typing import Dict, List, Optional, Set

_FENCE = re.compile(r"^[ \t]*```[^\n]*\n(.*?)(?:^[ \t]*```|\Z)", re.DOTALL | re.MULTILINE)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_NOT_A_BODY = (*_DEFINITIONS, ast.Import, ast.ImportFrom, ast.Expr, ast.Pass)


def _parse(code: str) -> Optional[ast.Module]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # invalid escapes in model code
            # compile() also rejects what ast.parse() lets through, such as a stray return.
            compile(code, "<response>", "exec", dont_inherit=True)
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _chunks(text: str) -> List[str]:
    """Split text into top-level statements, so prose around code can be skipped."""
    chunks: List[List[str]] = []
    decorated = False
    for line in text.splitlines():
        continues = not line.strip() or line[0] in " \t)]}" or decorated
        if continues and chunks:
            chunks[-1].append(line)
        else:
            chunks.append([line])
        decorated = line.startswith("@")
    return ["\n".join(chunk) for chunk in chunks]


def _blocks(text: str) -> List[str]:
    """Return the parts of text that are valid Python, in order."""
    if _parse(text):
        return [text]
    return [chunk for chunk in _chunks(text) if _parse(chunk)]


class _Statement:
    """One top-level statement, the names it sets and the global names it needs."""

    def __init__(self, node: ast.stmt, lines: List[str]):
        self.is_definition = isinstance(node, _DEFINITIONS)
        self.is_import = isinstance(node, (ast.Import, ast.ImportFrom))
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        self.source = "\n".join(lines[first - 1:node.end_lineno])
        self.sets = self._names_set(node)
        self.needs: Set[str] = set()
        tables = [symtable.symtable(ast.unparse(node), "<response>", "exec")]
        while tables:
            table = tables.pop()
            top = table.get_type() == "module"
            self.needs |= {s.get_name() for s in table.get_symbols() if s.is_referenced() and (top or s.is_global())}
            tables += table.get_children()

    def _names_set(self, node: ast.stmt) -> Set[str]:
        if self.is_definition:
            return {node.name}
        if isinstance(node, ast.Expr) or "__name__" in self.source:
            return set()  # example calls, prose and the main guard
        names = set()
        for part in ast.walk(node):
            if isinstance(part, ast.alias):
                names.add((part.asname or part.name).split(".")[0])
            elif isinstance(part, _DEFINITIONS):
                names.add(part.name)
            elif isinstance(getattr(part, "ctx", None), ast.Store):
                while isinstance(part, (ast.Attribute, ast.Subscript)):
                    part = part.value
                if isinstance(part, ast.Name):
                    names.add(part.id)
        return names


def _statements(code: str) -> List[_Statement]:
    lines = code.splitlines()
    return [_Statement(node, lines) for node in _parse(code).body]


def _select(blocks: List[str], entry_point: str) -> Optional[str]:
    """Return the last definition of entry_point and everything it depends on."""
    statements = [s for block in blocks for s in _statements(block)]
    setters: Dict[str, List[_Statement]] = {}
    for statement in statements:
        for name in statement.sets:
            if statement.is_definition:
                setters[name] = [statement]
            else:
                setters.setdefault(name, []).append(statement)
    if all(s.is_import for s in setters.get(entry_point, [])):
        return None
    wanted, queue = set(), [entry_point]
    while queue:
        for statement in setters.get(queue.pop(), []) + setters.get("*", []):
            if id(statement) not in wanted:
                wanted.add(id(statement))
                queue += statement.needs
    sources = list(dict.fromkeys(s.source for s in statements if id(s) in wanted))
    return "\n\n".join(sources)


def _complete(prompt: str, body: str, entry_point: str) -> Optional[str]:
    """Join a response that holds only the function body to the prompt."""
    if not body.strip():
        return None
    stub = prompt.rstrip() + "\n"
    indented = body[0] in " \t"
    for attempt in ([body] if indented else ["    " + body, textwrap.indent(body, "    ")]):
        # Prose or notes may follow the body, so stop at the first unindented line.
        ends = re.search(r"\n(?=[^\s])", attempt)
        for candidate in ([attempt, attempt[:ends.start()]] if ends else [attempt]):
            tree = _parse(stub + candidate)
            # A single word, an import or another function parses too, but implements nothing.
            if tree and any(getattr(node, "name", "") == entry_point
                            and not all(isinstance(part, _NOT_A_BODY) for part in node.body)
                            for node in tree.body):
                return _select([stub + candidate], entry_point)
    return None


def extract_solution(response: str, entry_point: str, prompt: str = "") -> Optional[str]:
    """Return the code that defines entry_point, or None if the response has none.

    Imports, constants and helpers that the function uses are kept. Example calls,
    asserts and unused code are left out. If the function appears more than once, the
    last version counts. prompt allows a response that holds only the function body.
    """
    if not response or not entry_point:
        return None
    fenced = [textwrap.dedent(block) for block in _FENCE.findall(response)]
    unfenced = re.sub(r"^[ \t]*```.*$", "", response, flags=re.MULTILINE)
    for texts in (fenced, [unfenced]):
        code = _select([block for text in texts for block in _blocks(text)], entry_point)
        if code:
            return code
    if prompt:
        for body in [*reversed(fenced), response]:
            code = _complete(prompt, body, entry_point)
            if code:
                return code
    return None


def prompt_context(prompt: str, entry_point: str) -> str:
    """Return the imports and helpers that the task itself provides before the function."""
    if not _parse(prompt):
        return ""
    return "\n\n".join(s.source for s in _statements(prompt) if entry_point not in s.sets)
