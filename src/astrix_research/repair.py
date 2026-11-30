from pydantic import Field

from .config import Price, StrictModel
from .execution import ExecutionStatus
from .providers import (
    BaseProvider,
    CostEstimate,
    Message,
    ModelRequest,
    ModelResponse,
    ProviderError,
    estimate_cost,
)
from .verification import VerificationEngine, VerificationRequest, VerificationResult


class Iteration(StrictModel):
    response: ModelResponse
    verification: VerificationResult
    estimated_cost: CostEstimate | None = None
    regressed_cases: list[str] = Field(default_factory=list)


class RepairResult(StrictModel):
    iterations: list[Iteration] = Field(min_length=1, max_length=6)
    stop_reason: str


def run_repair(
    provider: BaseProvider,
    verifier: VerificationEngine,
    request: ModelRequest,
    max_repairs: int = 3,
    price: Price | None = None,
) -> RepairResult:
    if not 0 <= max_repairs <= 5:
        raise ValueError("max_repairs must be between 0 and 5")
    history: list[Iteration] = []
    seen: set[tuple[object, ...]] = set()
    prior_passes: set[str] = set()
    current = request
    for _ in range(max_repairs + 1):
        try:
            response = provider.generate(current)
        except ProviderError:
            if not history:
                raise
            return RepairResult(iterations=history, stop_reason="provider_error")
        checked = verifier.verify(VerificationRequest(source=response.text))
        passes = {case.id for case in checked.cases if case.passed is True}
        failures = {case.id for case in checked.cases if case.passed is False}
        regressions = sorted(prior_passes & failures)
        prior_passes = passes
        history.append(
            Iteration(
                response=response,
                verification=checked,
                regressed_cases=regressions,
                estimated_cost=estimate_cost(response.usage, price) if price else None,
            )
        )
        if checked.valid:
            return RepairResult(iterations=history, stop_reason="verified")
        if checked.status in {
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.SANDBOX_UNAVAILABLE,
        }:
            return RepairResult(iterations=history, stop_reason=checked.status.value)
        signature = (
            tuple((d.code, d.message) for d in checked.diagnostics),
            tuple(sorted(failures)),
        )
        if signature in seen:
            return RepairResult(iterations=history, stop_reason="repeated_diagnostic")
        seen.add(signature)
        current = request.model_copy(
            update={
                "messages": [
                    *request.messages,
                    Message(role="assistant", content=response.text),
                    Message(
                        role="user",
                        content="Revise the code using these diagnostics. Use the original output format.\n"
                        + "; ".join(d.code for d in checked.diagnostics)
                        + f". Failed checks: {len(failures)}. Regressions: {len(regressions)}.",
                    ),
                ]
            }
        )
    return RepairResult(iterations=history, stop_reason="repair_limit")
