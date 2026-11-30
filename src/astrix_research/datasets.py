import hashlib
import importlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from .config import StrictModel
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
    rights_verified: bool = False
    consent_verified: bool = False

    def split(self) -> Literal["train", "validation", "test"]:
        bucket = int(hashlib.sha256(self.task_id.encode()).hexdigest()[:8], 16) % 100
        if bucket < 80:
            return "train"
        return "validation" if bucket < 90 else "test"


def load_records(
    path: Path,
    benchmark_ids: set[str],
    benchmark_prompts: set[str],
    *,
    training: bool = False,
) -> list[DatasetRecord]:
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
                record = DatasetRecord.model_validate_json(line)
            except ValueError:
                raise ValueError(f"Invalid record on line {number}.") from None
            if SECRET.search(record.model_dump_json()):
                raise ValueError(f"Potential secret on line {number}.")
            prompt = " ".join(record.prompt.casefold().split())
            if record.id in ids or prompt in prompts:
                raise ValueError(f"Duplicate record on line {number}.")
            if training and (
                record.benchmark
                or record.task_id in benchmark_ids
                or prompt in benchmark_prompts
                or not record.rights_verified
                or not record.consent_verified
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
