"""Versioned verification metadata and repair decisions for the paired evaluator."""

from time import perf_counter
from typing import Literal

from .config import StrictModel
from .execution import ExecutionBackend, ExecutionStatus
from .functional import FunctionalCase, FunctionalVerifier
from .output_protocol import Extraction, extract, interface_issue
from .verification import VerificationRequest, VerificationResult

Strategy = Literal["diagnostic", "contract", "regenerate"]
STRATEGIES: tuple[Strategy, ...] = ("diagnostic", "contract", "regenerate")
STRATEGY_INSTRUCTIONS: dict[Strategy, str] = {
    "diagnostic": "Fix the reported issue while preserving the public interface.",
    "contract": "Recheck the exact module-level callable, positional signature and required modules in the public task.",
    "regenerate": "Write a fresh solution using a different approach. Preserve the public interface and output format.",
}


class CandidateAudit(StrictModel):
    extraction: Extraction
    raw_format_valid: bool
    normalized_syntax_valid: bool
    entrypoint_valid: bool | None = None
    verification_overhead_seconds: float


def verify_normalized(
    raw: str,
    backend: ExecutionBackend,
    entrypoint: str,
    cases: list[FunctionalCase],
    *,
    multi_file: bool,
    required_modules: set[str],
    semantic: bool,
) -> tuple[VerificationResult, CandidateAudit]:
    started = perf_counter()
    parsed = extract(raw, multi_file=multi_file)
    audit = CandidateAudit(
        extraction=parsed,
        raw_format_valid=False,
        normalized_syntax_valid=False,
        verification_overhead_seconds=0,
    )
    if parsed.source is None:
        assert parsed.diagnostic is not None
        result = VerificationResult(
            valid=False,
            diagnostics=[parsed.diagnostic],
            status=ExecutionStatus.SYNTAX_ERROR,
            syntax_valid=False,
        )
    else:
        request = VerificationRequest(source=parsed.source)
        static = FunctionalVerifier(
            None, entrypoint, cases, multi_file=multi_file, normalize_fences=False
        ).verify(request)
        audit.normalized_syntax_valid = static.syntax_valid is True
        audit.raw_format_valid = (
            parsed.strategy == "raw" and audit.normalized_syntax_valid
        )
        result = static
        if static.valid and semantic:
            issue = interface_issue(
                parsed.source,
                entrypoint,
                {len(case.args) for case in cases},
                multi_file=multi_file,
                required_modules=required_modules,
            )
            audit.entrypoint_valid = issue is None
            if issue is not None:
                result = VerificationResult(
                    valid=False,
                    diagnostics=[issue],
                    status=ExecutionStatus.FUNCTIONAL_ERROR,
                    syntax_valid=True,
                )
    audit.verification_overhead_seconds = perf_counter() - started
    if result.valid and parsed.source is not None:
        result = FunctionalVerifier(
            backend, entrypoint, cases, multi_file=multi_file, normalize_fences=False
        ).verify(VerificationRequest(source=parsed.source))
    return result, audit
