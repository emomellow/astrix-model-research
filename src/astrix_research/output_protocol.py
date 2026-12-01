"""Deterministic extraction and static checks for the v0.2 protocol."""

import ast
import json
import re
from typing import Literal

from .config import StrictModel
from .verification import Diagnostic, DiagnosticSeverity

MAX_SOURCE = 100_000
FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})([a-zA-Z0-9_-]*)[ \t]*")
INTERFACE_CODES = frozenset(
    {
        "missing_entrypoint",
        "wrong_entrypoint_name",
        "nested_entrypoint",
        "signature_mismatch",
        "missing_module",
        "untestable_entrypoint",
    }
)


class Extraction(StrictModel):
    strategy: Literal["raw", "markdown", "rejected"]
    source: str | None = None
    diagnostic: Diagnostic | None = None


def diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(code=code, message=message, severity=DiagnosticSeverity.ERROR)


def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(pairs) != len(values):
        raise ValueError("Duplicate module name.")
    return values


def extract(raw: str, *, multi_file: bool) -> Extraction:
    def reject(message: str) -> Extraction:
        return Extraction(
            strategy="rejected", diagnostic=diagnostic("output_format", message)
        )

    if not raw.strip() or len(raw) > MAX_SOURCE:
        return reject("Expected nonempty source within the size limit.")
    raw = raw.strip()
    if not multi_file:
        try:
            # Whole valid Python wins, including backticks inside string literals.
            ast.parse(raw)
            return Extraction(strategy="raw", source=raw)
        except (SyntaxError, ValueError, RecursionError):
            pass
    lines = raw.splitlines()
    fences = [
        (index, match)
        for index, line in enumerate(lines)
        if (match := FENCE.fullmatch(line))
    ]
    if not fences and not any(
        line.lstrip().startswith(("```", "~~~")) for line in lines
    ):
        return (
            _bundle(raw, "raw")
            if multi_file
            else Extraction(strategy="raw", source=raw)
        )
    if (
        len(fences) != 2
        or sum(line.lstrip().startswith(("```", "~~~")) for line in lines) != 2
    ):
        return reject("Return one unambiguous fenced source block.")
    (start, opening), (end, closing) = fences
    tags = {"", "json"} if multi_file else {"", "py", "python", "python3"}
    if opening[2].lower() not in tags or closing[2] or opening[1] != closing[1]:
        return reject("Use a matching source fence for the requested format.")
    source = "\n".join(lines[start + 1 : end])
    if not source.strip():
        return reject("The source block is empty.")
    return (
        _bundle(source, "markdown")
        if multi_file
        else Extraction(strategy="markdown", source=source)
    )


def _bundle(source: str, strategy: Literal["raw", "markdown"]) -> Extraction:
    try:
        bundle = json.loads(source, object_pairs_hook=unique_pairs)
    except (ValueError, RecursionError):
        return Extraction(
            strategy="rejected",
            diagnostic=diagnostic(
                "invalid_bundle", "Return a JSON module map with unique names."
            ),
        )
    if isinstance(bundle, dict) and "solution" not in bundle:
        return Extraction(
            strategy="rejected",
            diagnostic=diagnostic(
                "missing_module", "The bundle requires a solution module."
            ),
        )
    return Extraction(strategy=strategy, source=source)


def interface_issue(
    source: str,
    entrypoint: str,
    argument_counts: set[int],
    *,
    multi_file: bool,
    required_modules: set[str],
) -> Diagnostic | None:
    modules = {}
    if multi_file:
        modules = json.loads(source)
        missing = required_modules - modules.keys()
        if missing:
            return diagnostic(
                "missing_module", "The bundle omits a module named in the public task."
            )
        source = modules["solution"]
    tree = ast.parse(source)
    functions = {
        item.name: item
        for item in tree.body
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    if entrypoint not in functions and multi_file:
        for statement in tree.body:
            if isinstance(statement, ast.ImportFrom) and statement.module in modules:
                for name in statement.names:
                    if (name.asname or name.name) == entrypoint:
                        return interface_issue(
                            modules[statement.module],
                            name.name,
                            argument_counts,
                            multi_file=False,
                            required_modules=set(),
                        )
    function = functions.get(entrypoint)
    if function is None:
        if any(
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name == entrypoint
            for node in ast.walk(tree)
        ):
            return diagnostic(
                "nested_entrypoint", "Expose the requested function at module scope."
            )
        if functions:
            return diagnostic(
                "wrong_entrypoint_name",
                "Use the exact callable name from the public task.",
            )
        return diagnostic(
            "missing_entrypoint", "Declare the requested function at module scope."
        )
    if isinstance(function, ast.AsyncFunctionDef):
        return diagnostic("untestable_entrypoint", "Expose a synchronous callable.")
    arguments = function.args
    maximum = len(arguments.posonlyargs) + len(arguments.args)
    minimum = maximum - len(arguments.defaults)
    if any(value is None for value in arguments.kw_defaults) or any(
        count < minimum or (arguments.vararg is None and count > maximum)
        for count in argument_counts
    ):
        return diagnostic(
            "signature_mismatch", "Match the positional signature in the public task."
        )
    return None
