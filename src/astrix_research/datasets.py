import hashlib
import importlib
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from .config import StrictModel
from .execution import ExecutionStatus
from .providers import TokenUsage
from .repair import Iteration
from .verification import Diagnostic

SECRET = re.compile(
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:ghp_|github_pat_|sk-|bedrock-api-key-)[\w-]{12,}|"
    r"(?:bearer|password|api[_ -]?key|token)\s*[:=]\s*[\"']?[\w+/=-]{12,}",
    re.IGNORECASE,
)


class DatasetRecord(StrictModel):
    id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    initial_response: str | None = None
    final_response: str | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    test_results: dict[str, bool] = Field(default_factory=dict)
    repair_history: list[Iteration] = Field(default_factory=list)
    model_id: str
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    token_usage: TokenUsage | None = None
    quality_score: float = Field(ge=0, le=1)
    dataset_version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    timestamp: datetime
    benchmark: bool = False
    provider: Literal["unknown", "mock", "bedrock"] = "unknown"
    provenance: str | None = Field(default=None, min_length=1)

    @property
    def quality_status(self) -> Literal["verified", "unverified"]:
        if self.repair_history:
            checked = self.repair_history[-1].verification
            if (
                checked.valid
                and checked.status == ExecutionStatus.SUCCESS
                and checked.isolated_execution
                and checked.cases
                and all(case.passed is True for case in checked.cases)
                and self.final_response == self.repair_history[-1].response.text
            ):
                return "verified"
        return "unverified"

    @property
    def training_eligible(self) -> bool:
        return (
            self.provider == "bedrock"
            and "mock" not in self.model_id.casefold()
            and self.quality_status == "verified"
            and self.provenance is not None
            and not self.benchmark
            and self.rights_verified
            and self.consent_verified
        )

    rights_verified: bool = False
    consent_verified: bool = False

    def split(self) -> Literal["train", "validation", "test"]:
        bucket = int(hashlib.sha256(self.task_id.encode()).hexdigest()[:8], 16) % 100
        if bucket < 80:
            return "train"
        return "validation" if bucket < 90 else "test"


def prompt_key(prompt: str) -> str:
    return " ".join(
        re.findall(r"\w+", unicodedata.normalize("NFKC", prompt).casefold())
    )


def load_records(
    path: Path,
    benchmark_ids: set[str],
    benchmark_prompts: set[str],
    *,
    training: bool = False,
) -> list[DatasetRecord]:
    blocked_prompts = {prompt_key(item) for item in benchmark_prompts}
    records = []
    ids: set[str] = set()
    prompts: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if SECRET.search(line):
                raise ValueError(f"Potential secret on line {number}.")
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise TypeError
                payload.pop("quality_status", None)
                payload.pop("training_eligible", None)
                record = DatasetRecord.model_validate(payload)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid record on line {number}.") from None
            if SECRET.search(record.model_dump_json()):
                raise ValueError(f"Potential secret on line {number}.")
            prompt = prompt_key(record.prompt)
            if record.id in ids or prompt in prompts:
                raise ValueError(f"Duplicate record on line {number}.")
            if training and (
                not record.training_eligible
                or record.task_id.casefold() in benchmark_ids
                or any(key and f" {key} " in f" {prompt} " for key in blocked_prompts)
            ):
                raise ValueError(f"Ineligible training record on line {number}.")
            ids.add(record.id)
            prompts.add(prompt)
            records.append(record)
    if not records:
        raise ValueError("Dataset is empty.")
    return records


def export_records(records: list[DatasetRecord], path: Path) -> None:
    if not records:
        raise ValueError("No dataset records match the filters.")
    if path.suffix == ".jsonl":
        with path.open("x", encoding="utf-8") as output:
            for record in records:
                output.write(record.model_dump_json() + "\n")
    elif path.suffix == ".parquet":
        try:
            arrow = importlib.import_module("pyarrow")
            parquet = importlib.import_module("pyarrow.parquet")
        except ImportError:
            raise ValueError("Install astrix-research[analysis] for Parquet.") from None
        table = arrow.Table.from_pylist(
            [
                {
                    "id": item.id,
                    "task_id": item.task_id,
                    "split": item.split(),
                    "record_json": item.model_dump_json(),
                }
                for item in records
            ]
        )
        with path.open("xb") as binary_output:
            parquet.write_table(table, binary_output)
    else:
        raise ValueError("Choose an output ending in .jsonl or .parquet.")
