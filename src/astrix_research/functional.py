import ast
import json

from pydantic import Field, JsonValue

from .config import StrictModel
from .execution import (
    ExecutionBackend,
    ExecutionLimits,
    ExecutionRequest,
    ExecutionStatus,
)
from .verification import (
    CaseResult,
    Diagnostic,
    DiagnosticSeverity,
    PythonAstVerifier,
    VerificationRequest,
    VerificationResult,
)


class FunctionalCase(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")
    args: list[JsonValue]
    expected: JsonValue


def _rejected(source: str) -> bool:
    blocked = {
        "os",
        "sys",
        "subprocess",
        "socket",
        "ctypes",
        "multiprocessing",
        "importlib",
    }
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(
            item.name.split(".")[0] in blocked for item in node.names
        ):
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in blocked
        ):
            return True
        if isinstance(node, ast.Name) and node.id in {
            "eval",
            "exec",
            "compile",
            "__import__",
            "open",
        }:
            return True
    return False


def _outcome(
    status: ExecutionStatus,
    *,
    syntax_valid: bool,
    cases: list[CaseResult] | None = None,
) -> VerificationResult:
    messages = {
        ExecutionStatus.SYNTAX_ERROR: "The runtime rejected candidate syntax.",
        ExecutionStatus.FUNCTIONAL_ERROR: "One or more independent tests failed.",
        ExecutionStatus.SECURITY_REJECTION: "Source violates the static evaluation policy.",
        ExecutionStatus.TIMEOUT: "Candidate exceeded the execution deadline.",
        ExecutionStatus.RESOURCE_LIMIT: "Candidate exceeded an execution resource limit.",
        ExecutionStatus.SANDBOX_UNAVAILABLE: "A compatible isolated runtime is unavailable.",
        ExecutionStatus.INFRASTRUCTURE_ERROR: "The execution infrastructure failed.",
    }
    return VerificationResult(
        valid=status == ExecutionStatus.SUCCESS,
        status=status,
        syntax_valid=syntax_valid,
        cases=cases or [],
        diagnostics=[]
        if status == ExecutionStatus.SUCCESS
        else [
            Diagnostic(
                code=status.value,
                severity=DiagnosticSeverity.ERROR,
                message=messages[status],
            )
        ],
    )


class FunctionalVerifier:
    def __init__(
        self,
        backend: ExecutionBackend | None,
        entrypoint: str,
        cases: list[FunctionalCase],
        limits: ExecutionLimits | None = None,
        *,
        multi_file: bool = False,
        normalize_fences: bool = True,
    ) -> None:
        if not cases or len(cases) != len({case.id for case in cases}):
            raise ValueError("Independent tests require unique case IDs.")
        self.backend = backend
        self.entrypoint = entrypoint
        self.cases = cases
        self.limits = limits or ExecutionLimits()
        self.multi_file = multi_file
        self.normalize_fences = normalize_fences

    def verify(self, request: VerificationRequest) -> VerificationResult:
        source = request.source.strip()
        lines = source.splitlines()
        if (
            self.normalize_fences
            and len(lines) >= 3
            and lines[0] in {"```python", "```"}
            and lines[-1] == "```"
        ):
            source = "\n".join(lines[1:-1])
        modules: dict[str, str] = {}
        if self.multi_file:
            try:
                bundle = json.loads(source) if len(source) <= 100_000 else None
                if (
                    not isinstance(bundle, dict)
                    or not 2 <= len(bundle) <= 8
                    or "solution" not in bundle
                    or any(
                        not name.isascii()
                        or not name.isidentifier()
                        or not isinstance(value, str)
                        for name, value in bundle.items()
                    )
                ):
                    raise ValueError
                source = bundle.pop("solution")
                modules = bundle
            except (ValueError, RecursionError):
                return VerificationResult(
                    valid=False,
                    status=ExecutionStatus.SYNTAX_ERROR,
                    syntax_valid=False,
                    diagnostics=[
                        Diagnostic(
                            code="invalid_bundle",
                            severity=DiagnosticSeverity.ERROR,
                            message="Expected a JSON map of Python modules.",
                        )
                    ],
                )
        for candidate in (source, *modules.values()):
            syntax = PythonAstVerifier().verify(
                request.model_copy(update={"source": candidate})
            )
            if not syntax.valid:
                return syntax.model_copy(
                    update={
                        "status": ExecutionStatus.SYNTAX_ERROR,
                        "syntax_valid": False,
                    }
                )
        if any(_rejected(candidate) for candidate in (source, *modules.values())):
            return _outcome(ExecutionStatus.SECURITY_REJECTION, syntax_valid=True)
        if self.backend is None:
            return VerificationResult(valid=True, syntax_valid=True, diagnostics=[])
        capabilities = self.backend.capabilities
        if not capabilities.available or not (
            capabilities.isolated or capabilities.backend == "mock"
        ):
            return _outcome(ExecutionStatus.SANDBOX_UNAVAILABLE, syntax_valid=True)
        results = []
        for case in self.cases:
            result = self.backend.execute(
                ExecutionRequest(
                    source=source,
                    entrypoint=self.entrypoint,
                    args=case.args,
                    modules=modules,
                    limits=self.limits,
                )
            )
            status = result.status
            if status == ExecutionStatus.SUCCESS and json.dumps(
                result.value, sort_keys=True
            ) != json.dumps(case.expected, sort_keys=True):
                status = ExecutionStatus.FUNCTIONAL_ERROR
            passed = status == ExecutionStatus.SUCCESS
            if status in {
                ExecutionStatus.SANDBOX_UNAVAILABLE,
                ExecutionStatus.INFRASTRUCTURE_ERROR,
            }:
                results.append(
                    CaseResult(
                        id=case.id,
                        status=status,
                        passed=None,
                        duration_seconds=result.duration_seconds,
                    )
                )
                return _outcome(status, syntax_valid=True, cases=results)
            results.append(
                CaseResult(
                    id=case.id,
                    status=status,
                    passed=passed,
                    duration_seconds=result.duration_seconds,
                )
            )
        overall = next(
            (
                status
                for status in (
                    ExecutionStatus.RESOURCE_LIMIT,
                    ExecutionStatus.TIMEOUT,
                    ExecutionStatus.SECURITY_REJECTION,
                    ExecutionStatus.SYNTAX_ERROR,
                    ExecutionStatus.FUNCTIONAL_ERROR,
                )
                if any(case.status == status for case in results)
            ),
            ExecutionStatus.SUCCESS,
        )
        return _outcome(overall, syntax_valid=True, cases=results).model_copy(
            update={"isolated_execution": capabilities.isolated}
        )
