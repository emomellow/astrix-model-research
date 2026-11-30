from pydantic import Field

from .config import Price, StrictModel
from .providers import (
    BaseProvider,
    CostEstimate,
    Message,
    ModelRequest,
    ModelResponse,
    estimate_cost,
)
from .verification import VerificationEngine, VerificationRequest, VerificationResult


class Iteration(StrictModel):
    response: ModelResponse
    verification: VerificationResult
    estimated_cost: CostEstimate | None = None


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
    history = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    current = request
    for _ in range(max_repairs + 1):
        response = provider.generate(current)
        checked = verifier.verify(VerificationRequest(source=response.text))
        history.append(
            Iteration(
                response=response,
                verification=checked,
                estimated_cost=estimate_cost(response.usage, price) if price else None,
            )
        )
        if checked.valid:
            return RepairResult(iterations=history, stop_reason="verified")
        signature = tuple((d.code, d.message) for d in checked.diagnostics)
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
                        content="Revise the code using these diagnostics. Return raw Python only.\n"
                        + checked.model_dump_json(),
                    ),
                ]
            }
        )
    return RepairResult(iterations=history, stop_reason="repair_limit")
