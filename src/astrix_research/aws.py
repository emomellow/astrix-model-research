"""Explicitly authorized Bedrock adapter construction."""

import importlib
from collections.abc import Callable
from datetime import date, timedelta
from typing import cast
from urllib.parse import urlsplit

from .budget import BudgetLedger
from .config import ModelConfig
from .providers import (
    BedrockProvider,
    ConverseClient,
    CostEstimate,
    ModelRequest,
    TokenUsage,
    estimate_cost,
)


def quote(model: ModelConfig, input_tokens: int, output_tokens: int) -> CostEstimate:
    price = model.prices.get(model.region)
    if price is None:
        raise ValueError("No pricing entry for the configured region.")
    return estimate_cost(
        TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens), price
    )


def guarded_bedrock(
    model: ModelConfig,
    ledger: BudgetLedger,
    experiment: str,
    upper_bound_input_tokens: Callable[[ModelRequest], int],
    *,
    confirmed: bool = False,
    region_access_verified: bool = False,
) -> BedrockProvider:
    price = model.prices.get(model.region)
    today = date.today()
    source = urlsplit(price.source) if price is not None else None
    if not (
        model.live_inference_enabled
        and ledger.config.live_inference_enabled
        and confirmed
    ):
        raise ValueError(
            "Live inference requires both opt-ins and explicit confirmation."
        )
    if (
        not region_access_verified
        or price is None
        or source is None
        or source.scheme != "https"
        or source.netloc != "aws.amazon.com"
        or source.path.rstrip("/") != "/bedrock/pricing"
        or not today - timedelta(days=30) <= price.recorded_on <= today
    ):
        raise ValueError(
            "Verify regional access and current official pricing before live inference."
        )

    def reserve(request: ModelRequest) -> int:
        if (
            request.model_id != model.model_id
            or request.config.max_output_tokens > model.max_output_tokens
        ):
            raise ValueError(
                "The model or output limit is outside the approved configuration."
            )
        tokens = upper_bound_input_tokens(request)
        if not 1 <= tokens <= 131072:
            raise ValueError("An input token upper bound within 1..131072 is required.")
        estimate = quote(model, tokens, request.config.max_output_tokens)
        return ledger.reserve(experiment, estimate.amount, confirmed=confirmed)

    def settle(reservation: int, usage: TokenUsage) -> None:
        ledger.settle(reservation, estimate_cost(usage, price).amount)

    def client(timeout: int) -> ConverseClient:
        boto3 = importlib.import_module("boto3")
        botocore = importlib.import_module("botocore.config")
        return cast(
            ConverseClient,
            boto3.client(
                "bedrock-runtime",
                region_name=model.region,
                config=botocore.Config(
                    connect_timeout=timeout,
                    read_timeout=timeout,
                    retries={"total_max_attempts": 1},
                ),
            ),
        )

    return BedrockProvider(client, reserve, settle)
