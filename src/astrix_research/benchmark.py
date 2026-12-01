import hashlib
import platform
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter

from .config import StrictModel
from .execution import (
    ExecutionBackend,
    ExecutionLimits,
    ExecutionStatus,
    SandboxCapabilities,
)
from .functional import FunctionalCase, FunctionalVerifier
from .providers import Message, MockProvider, ModelRequest
from .repair import RepairResult, run_repair
from .verification import PythonAstVerifier, VerificationEngine


class BenchmarkConfig(StrictModel):
    schema_version: Literal[1, 2]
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
        "edge_cases",
        "refactoring",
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
    entrypoint: str | None = None
    cases: list[FunctionalCase] = Field(default_factory=list)

    def prompt(self) -> str:
        output = (
            "Return a JSON object mapping module names (without .py) to source, with solution as the entry module."
            if self.category == "multi_file" and self.cases
            else "Return raw Python."
        )
        return f"{self.description}\n{self.input}\n{self.expected_behavior}\n{output}"


class TaskResult(StrictModel):
    task_id: str
    task_version: int
    repair: RepairResult


class BenchmarkRun(StrictModel):
    schema_version: Literal[1, 2] = 1
    id: str
    created_at: datetime
    task_sha256: str
    provider: Literal["mock"] = "mock"
    model_id: Literal["mock-fixtures-v1", "mock-fixtures-v2"] = "mock-fixtures-v1"
    max_repairs: int
    environment: str | None = None
    source_commit: str | None = None
    source_dirty: bool | None = None
    sandbox: SandboxCapabilities | None = None
    execution_limits: ExecutionLimits | None = None
    results: list[TaskResult] = Field(min_length=1)


def load_tasks(path: Path) -> tuple[list[Task], str]:
    raw = path.read_bytes()
    tasks = TypeAdapter(list[Task]).validate_json(raw)
    if not tasks or len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Pilot must contain unique tasks.")
    return tasks, hashlib.sha256(raw).hexdigest()


def run_benchmark(
    path: Path, max_repairs: int, backend: ExecutionBackend | None = None
) -> BenchmarkRun:
    tasks, digest = load_tasks(path)
    results = []
    limits = ExecutionLimits()
    for task in tasks:
        prompt = task.prompt()
        provider = MockProvider({prompt: task.fixtures})
        request = ModelRequest(
            model_id="mock-fixtures-v2", messages=[Message(role="user", content=prompt)]
        )
        verifier: VerificationEngine = PythonAstVerifier()
        if task.entrypoint and task.cases:
            verifier = FunctionalVerifier(
                backend,
                task.entrypoint,
                task.cases,
                limits,
                multi_file=task.category == "multi_file",
            )
        repair = run_repair(provider, verifier, request, max_repairs)
        results.append(
            TaskResult(task_id=task.id, task_version=task.version, repair=repair)
        )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=3
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        commit = None
        dirty = None
    return BenchmarkRun(
        schema_version=2,
        environment=f"Python {platform.python_version()} on {platform.platform()}",
        source_commit=commit,
        source_dirty=dirty,
        model_id="mock-fixtures-v2",
        sandbox=backend.capabilities if backend is not None else None,
        execution_limits=limits if backend is not None else None,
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
    first = [task.repair.iterations[0].verification for task in run.results]
    final = [task.repair.iterations[-1].verification for task in run.results]
    unknown = {
        ExecutionStatus.INFRASTRUCTURE_ERROR,
        ExecutionStatus.SANDBOX_UNAVAILABLE,
    }
    functional = run.sandbox is not None and run.sandbox.isolated
    measured_first = [
        item for item in first if item.status is not None and item.status not in unknown
    ]
    measured_final = [
        item for item in final if item.status is not None and item.status not in unknown
    ]
    final_cases = [
        case
        for item in measured_final
        for case in item.cases
        if case.passed is not None
    ]
    all_cases = [case for attempt in attempts for case in attempt.verification.cases]
    comparable = [
        attempt
        for task in run.results
        for previous, attempt in zip(
            task.repair.iterations, task.repair.iterations[1:], strict=False
        )
        if any(case.passed is True for case in previous.verification.cases)
        and any(case.passed is not None for case in attempt.verification.cases)
    ]
    repaired = [
        (initial, last)
        for initial, last in zip(first, final, strict=True)
        if not initial.valid
        and initial.status not in unknown
        and last.status not in unknown
    ]
    return {
        "run_id": run.id,
        "provider": run.provider,
        "tasks": len(run.results),
        "sandbox": run.sandbox.model_dump(mode="json")
        if run.sandbox is not None
        else None,
        "final_statuses": dict(
            Counter(
                item.status.value if item.status is not None else "static_only"
                for item in final
            )
        ),
        "syntax_validity": sum(
            item.syntax_valid if item.syntax_valid is not None else item.valid
            for item in final
        )
        / len(final),
        "task_completion_rate": (
            sum(item.status not in unknown for item in final) / len(final)
        ),
        "repair_success_rate": (
            sum(last.valid for _, last in repaired) / len(repaired)
            if repaired
            else None
        ),
        "repair_iterations": len(attempts) - len(run.results),
        "input_tokens": sum(item.response.usage.input_tokens for item in attempts),
        "output_tokens": sum(item.response.usage.output_tokens for item in attempts),
        "latency_seconds": sum(item.response.latency_seconds for item in attempts),
        "estimated_cost_usd": "0",
        "pass_at_1": (
            sum(item.valid for item in measured_first) / len(measured_first)
            if functional and measured_first
            else None
        ),
        "functional_correctness": (
            sum(item.valid for item in measured_final) / len(measured_final)
            if functional and measured_final
            else None
        ),
        "test_pass_rate": (
            sum(case.passed is True for case in final_cases) / len(final_cases)
            if functional and final_cases
            else None
        ),
        "regression_rate": (
            sum(bool(attempt.regressed_cases) for attempt in comparable)
            / len(comparable)
            if functional and comparable
            else None
        ),
        "execution_duration_seconds": (
            sum(case.duration_seconds for case in all_cases)
            if functional and all_cases
            else None
        ),
    }
