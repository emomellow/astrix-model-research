from collections.abc import Callable, Mapping
from decimal import Decimal
from enum import StrEnum
from time import perf_counter, sleep
from typing import Any, Literal, Protocol

from pydantic import Field

from .config import Price, StrictModel


class Message(StrictModel):
    role: Literal["user", "assistant"]
    content: str


class InferenceConfig(StrictModel):
    temperature: float = Field(default=0.1, ge=0, le=1)
    max_output_tokens: int = Field(default=4096, gt=0)
    timeout: int = Field(default=30, ge=1, le=300)
    retries: int = Field(default=0, ge=0, le=3)


class ModelRequest(StrictModel):
    model_id: str
    messages: list[Message] = Field(min_length=1)
    system: str | None = None
    config: InferenceConfig = Field(default_factory=InferenceConfig)


class TokenUsage(StrictModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class CostEstimate(StrictModel):
    amount: Decimal = Field(ge=0)
    currency: Literal["USD"] = "USD"


def estimate_cost(usage: TokenUsage, price: Price) -> CostEstimate:
    return CostEstimate(
        amount=(
            usage.input_tokens * price.input_per_million
            + usage.output_tokens * price.output_per_million
        )
        / 1_000_000
    )


class ModelResponse(StrictModel):
    text: str
    usage: TokenUsage
    latency_seconds: float = Field(ge=0)
    stop_reason: str


class ModelCapabilities(StrictModel):
    system_messages: bool = True
    tool_calling: bool = False


class ErrorKind(StrEnum):
    DISABLED = "disabled"
    ACCOUNT_VERIFICATION = "account_verification"
    PERMISSION = "permission"
    TRANSIENT = "transient"
    INVALID_RESPONSE = "invalid_response"
    REQUEST = "request"


class ProviderError(Exception):
    def __init__(self, kind: ErrorKind) -> None:
        self.kind = kind
        super().__init__(kind.value)


class BaseProvider(Protocol):
    capabilities: ModelCapabilities

    def generate(self, request: ModelRequest) -> ModelResponse: ...


class MockProvider:
    capabilities = ModelCapabilities()

    def __init__(self, outputs: Mapping[str, list[str]]) -> None:
        self.outputs = {key: iter(values) for key, values in outputs.items()}

    def generate(self, request: ModelRequest) -> ModelResponse:
        try:
            text = next(self.outputs[request.messages[0].content])
        except (KeyError, StopIteration):
            raise ProviderError(ErrorKind.REQUEST) from None
        return ModelResponse(
            text=text,
            latency_seconds=0,
            stop_reason="fixture",
            usage=TokenUsage(input_tokens=0, output_tokens=0),
        )


class ConverseClient(Protocol):
    def converse(self, **kwargs: Any) -> dict[str, Any]: ...


class BedrockProvider:
    capabilities = ModelCapabilities()

    def __init__(
        self,
        client_factory: Callable[[int], ConverseClient],
        authorize: Callable[[ModelRequest], int | None] | None = None,
        settle: Callable[[int, TokenUsage], None] | None = None,
    ) -> None:
        self.client_factory = client_factory
        self.authorize = authorize
        self.settle = settle

    def generate(self, request: ModelRequest) -> ModelResponse:
        if self.authorize is None:
            raise ProviderError(ErrorKind.DISABLED)
        kwargs: dict[str, Any] = {
            "modelId": request.model_id,
            "messages": [
                {"role": m.role, "content": [{"text": m.content}]}
                for m in request.messages
            ],
            "inferenceConfig": {
                "temperature": request.config.temperature,
                "maxTokens": request.config.max_output_tokens,
            },
        }
        if request.system:
            kwargs["system"] = [{"text": request.system}]
        started = perf_counter()
        for attempt in range(request.config.retries + 1):
            reservation = self.authorize(request)
            try:
                payload = self.client_factory(request.config.timeout).converse(**kwargs)
            except Exception as exc:  # noqa: BLE001 - Adapt third-party provider errors.
                err = getattr(exc, "response", {}).get("Error", {})
                code = err.get("Code", type(exc).__name__)
                if code == "AccessDeniedException":
                    kind = (
                        ErrorKind.ACCOUNT_VERIFICATION
                        if "currently being verified" in err.get("Message", "").lower()
                        else ErrorKind.PERMISSION
                    )
                elif code in {
                    "UnauthorizedException",
                    "UnrecognizedClientException",
                    "ExpiredTokenException",
                }:
                    kind = ErrorKind.PERMISSION
                elif code in {
                    "ThrottlingException",
                    "ServiceUnavailableException",
                    "InternalServerException",
                    "ConnectTimeoutError",
                    "ReadTimeoutError",
                    "EndpointConnectionError",
                    "TimeoutError",
                }:
                    kind = ErrorKind.TRANSIENT
                else:
                    kind = ErrorKind.REQUEST
                if kind != ErrorKind.TRANSIENT or attempt == request.config.retries:
                    raise ProviderError(kind) from None
                sleep(0.25 * 2**attempt)
                continue
            try:
                usage = TokenUsage(
                    input_tokens=payload["usage"]["inputTokens"],
                    output_tokens=payload["usage"]["outputTokens"],
                )
            except (KeyError, TypeError, ValueError):
                raise ProviderError(ErrorKind.INVALID_RESPONSE) from None
            if self.settle is not None and reservation is not None:
                self.settle(reservation, usage)
            try:
                text = "".join(
                    block["text"]
                    for block in payload["output"]["message"]["content"]
                    if "text" in block
                )
                if not text:
                    raise ValueError("missing text")
                return ModelResponse(
                    text=text,
                    latency_seconds=perf_counter() - started,
                    stop_reason=payload["stopReason"],
                    usage=usage,
                )
            except (KeyError, TypeError, ValueError):
                raise ProviderError(ErrorKind.INVALID_RESPONSE) from None
        raise AssertionError("unreachable")
