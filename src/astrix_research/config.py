from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class BudgetConfig(StrictModel):
    currency: Literal["USD"] = "USD"
    total_experiment_budget: Decimal = Field(default=Decimal(50), gt=0)
    max_single_experiment_cost: Decimal = Field(default=Decimal(5), gt=0)
    max_single_request_cost: Decimal = Field(default=Decimal("0.10"), gt=0)
    require_live_inference_confirmation: Literal[True] = True
    live_inference_enabled: bool = False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid")
    repair_iterations: int = Field(default=3, ge=0, le=5)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)


class Price(StrictModel):
    currency: Literal["USD"]
    input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)
    recorded_on: date
    source: str = Field(min_length=1)


class ModelConfig(StrictModel):
    provider: Literal["bedrock"]
    model_id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    temperature: float = Field(ge=0, le=1)
    max_output_tokens: int = Field(gt=0)
    live_inference_enabled: bool = False
    prices: dict[str, Price]


def load_yaml[T: BaseModel](path: Path, schema: type[T]) -> T:
    return schema.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
