import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter

from .config import StrictModel
from .providers import Message, MockProvider, ModelRequest
from .repair import RepairResult, run_repair
from .verification import PythonAstVerifier


class BenchmarkConfig(StrictModel):
    schema_version: Literal[1]
    tasks: Literal["benchmarks/tasks/pilot.json"]


class Task(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{2,63}$")
    category: Literal[
        "code_generation",
        "bug_fixing",
        "algorithmic_reasoning",
        "architecture",
        "secure_code",
        "multi_file",
    ]
    difficulty: Literal["easy", "medium", "hard"]
    language: Literal["python"]
    description: str
    input: str
    expected_behavior: str
    tests: list[str] = Field(min_length=1)
    criteria: list[str] = Field(min_length=1)
    source: str
    license: str
    version: int = Field(ge=1)
    fixtures: list[str] = Field(min_length=1)

    def prompt(self) -> str:
        return f"{self.description}\n{self.input}\n{self.expected_behavior}\nReturn raw Python."


class TaskResult(StrictModel):
    task_id: str
    task_version: int
    repair: RepairResult


class BenchmarkRun(StrictModel):
    schema_version: Literal[1] = 1
    id: str
    created_at: datetime
    task_sha256: str
    provider: Literal["mock"] = "mock"
    model_id: Literal["mock-fixtures-v1"] = "mock-fixtures-v1"
    max_repairs: int
    results: list[TaskResult] = Field(min_length=1)


def load_tasks(path: Path) -> tuple[list[Task], str]:
    raw = path.read_bytes()
    tasks = TypeAdapter(list[Task]).validate_json(raw)
    if not tasks or len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Pilot must contain unique tasks.")
    return tasks, hashlib.sha256(raw).hexdigest()


def run_benchmark(path: Path, max_repairs: int) -> BenchmarkRun:
    tasks, digest = load_tasks(path)
    results = []
    for task in tasks:
        prompt = task.prompt()
        provider = MockProvider({prompt: task.fixtures})
        request = ModelRequest(
            model_id="mock-fixtures-v1", messages=[Message(role="user", content=prompt)]
        )
        repair = run_repair(provider, PythonAstVerifier(), request, max_repairs)
        results.append(
            TaskResult(task_id=task.id, task_version=task.version, repair=repair)
        )
    return BenchmarkRun(
        id=str(uuid4()),
        created_at=datetime.now(UTC),
        task_sha256=digest,
        max_repairs=max_repairs,
        results=results,
    )


def summarize(run: BenchmarkRun) -> dict[str, object]:
    attempts = [
        attempt for result in run.results for attempt in result.repair.iterations
    ]
    repaired = [
        item for item in run.results if not item.repair.iterations[0].verification.valid
    ]
    return {
        "run_id": run.id,
        "provider": run.provider,
        "tasks": len(run.results),
        "syntax_validity": sum(
            item.repair.iterations[-1].verification.valid for item in run.results
        )
        / len(run.results),
        "task_completion_rate": len(run.results) / len(run.results),
        "repair_success_rate": (
            sum(item.repair.stop_reason == "verified" for item in repaired)
            / len(repaired)
            if repaired
            else None
        ),
        "repair_iterations": len(attempts) - len(run.results),
        "input_tokens": sum(item.response.usage.input_tokens for item in attempts),
        "output_tokens": sum(item.response.usage.output_tokens for item in attempts),
        "latency_seconds": sum(item.response.latency_seconds for item in attempts),
        "estimated_cost_usd": "0",
        "pass_at_1": None,
        "functional_correctness": None,
        "test_pass_rate": None,
        "regression_rate": None,
    }
