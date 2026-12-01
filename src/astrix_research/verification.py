import ast
from enum import StrEnum
from typing import Protocol

from pydantic import Field

from .config import StrictModel
from .execution import ExecutionStatus


class DiagnosticSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class Diagnostic(StrictModel):
    code: str
    severity: DiagnosticSeverity
    message: str
    line: int | None = None
    column: int | None = None


class VerificationRequest(StrictModel):
    source: str
    language: str = "python"


class CaseResult(StrictModel):
    id: str
    status: ExecutionStatus
    passed: bool | None
    duration_seconds: float


class VerificationResult(StrictModel):
    valid: bool
    diagnostics: list[Diagnostic]
    status: ExecutionStatus | None = None
    syntax_valid: bool | None = None
    isolated_execution: bool = False
    cases: list[CaseResult] = Field(default_factory=list)


class VerificationEngine(Protocol):
    def verify(self, request: VerificationRequest) -> VerificationResult: ...


class AstrixAdapter(VerificationEngine, Protocol):
    """Contract for the external Astrix verifier when its implementation is available."""


class PythonAstVerifier:
    def verify(self, request: VerificationRequest) -> VerificationResult:
        if (
            request.language != "python"
            or not request.source.strip()
            or len(request.source) > 100_000
        ):
            return VerificationResult(
                valid=False,
                diagnostics=[
                    Diagnostic(
                        code="unsupported_source",
                        severity=DiagnosticSeverity.ERROR,
                        message="Expected nonempty Python source within 100,000 characters.",
                    )
                ],
            )
        try:
            tree = ast.parse(request.source)
            compile(tree, "<candidate>", "exec")
        except (SyntaxError, ValueError, RecursionError) as exc:
            return VerificationResult(
                valid=False,
                diagnostics=[
                    Diagnostic(
                        code="python_syntax",
                        severity=DiagnosticSeverity.ERROR,
                        message=exc.msg
                        if isinstance(exc, SyntaxError)
                        else "Source exceeds parser limits.",
                        line=getattr(exc, "lineno", None),
                        column=getattr(exc, "offset", None),
                    )
                ],
            )
        return VerificationResult(valid=True, diagnostics=[])
