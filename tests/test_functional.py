import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import BinaryIO

import pytest

from astrix_research.benchmark import load_tasks, run_benchmark, summarize
from astrix_research.budget import BudgetExceeded, BudgetLedger
from astrix_research.config import BudgetConfig
from astrix_research.datasets import DatasetRecord, export_records, load_records
from astrix_research.execution import (
    ISOLATION_READY,
    ContainerExecutionBackend,
    ExecutionLimits,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    MockExecutionBackend,
    SandboxCapabilities,
)
from astrix_research.functional import FunctionalCase, FunctionalVerifier
from astrix_research.providers import Message, MockProvider, ModelRequest
from astrix_research.repair import run_repair
from astrix_research.verification import VerificationRequest

SOURCE = "def f(x): return x + 1"
IMAGE = "sha256:" + "a" * 64
CASES = [
    FunctionalCase(id="zero", args=[0], expected=1),
    FunctionalCase(id="negative", args=[-2], expected=-1),
]


def key(source: str, value: int) -> str:
    return ExecutionRequest(
        source=source, entrypoint="f", args=[value]
    ).model_dump_json()


@pytest.mark.parametrize(
    ("status", "expected", "passes"),
    [
        (ExecutionStatus.SUCCESS, ExecutionStatus.SUCCESS, True),
        (ExecutionStatus.FUNCTIONAL_ERROR, ExecutionStatus.FUNCTIONAL_ERROR, False),
        (ExecutionStatus.TIMEOUT, ExecutionStatus.TIMEOUT, False),
        (ExecutionStatus.RESOURCE_LIMIT, ExecutionStatus.RESOURCE_LIMIT, False),
        (
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            None,
        ),
        (
            ExecutionStatus.SANDBOX_UNAVAILABLE,
            ExecutionStatus.SANDBOX_UNAVAILABLE,
            None,
        ),
    ],
)
def test_functional_status(
    status: ExecutionStatus, expected: ExecutionStatus, passes: bool | None
) -> None:
    verified = FunctionalVerifier(
        MockExecutionBackend(
            {
                key(SOURCE, 0): ExecutionResult(status=status, value=1),
            }
        ),
        "f",
        CASES[:1],
    ).verify(VerificationRequest(source=SOURCE))
    assert verified.status == expected
    assert verified.cases[0].passed is passes
    assert verified.valid is (passes is True)
    assert not verified.isolated_execution


def test_fenced_output_and_security_policy() -> None:
    verifier = FunctionalVerifier(
        MockExecutionBackend(
            {
                key(SOURCE, 0): ExecutionResult(
                    status=ExecutionStatus.SUCCESS, value=1
                ),
            }
        ),
        "f",
        CASES[:1],
    )
    assert verifier.verify(
        VerificationRequest(source="\x60\x60\x60python\n" + SOURCE + "\n\x60\x60\x60")
    ).valid
    assert (
        verifier.verify(VerificationRequest(source="def f(")).status
        == ExecutionStatus.SYNTAX_ERROR
    )
    for source in ("import socket", "from os import path", "open('file')"):
        assert (
            verifier.verify(VerificationRequest(source=source)).status
            == ExecutionStatus.SECURITY_REJECTION
        )


def test_missing_container(monkeypatch: pytest.MonkeyPatch) -> None:
    def inspect(*args: object) -> bytes:
        return b'{"OSType":"linux","MemoryLimit":false}'

    monkeypatch.setattr(ContainerExecutionBackend, "_inspect", staticmethod(inspect))
    backend = ContainerExecutionBackend(IMAGE)
    assert not backend.capabilities.available
    assert backend.execute(
        ExecutionRequest(source=SOURCE, entrypoint="f", args=[0])
    ).status == (ExecutionStatus.SANDBOX_UNAVAILABLE)
    run = run_benchmark(Path("benchmarks/tasks/pilot.json"), 3, backend)
    report = summarize(run)
    assert report["final_statuses"] == {"sandbox_unavailable": 30}
    assert report["task_completion_rate"] == 0
    assert report["pass_at_1"] is None


def test_docker_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    def inspect(command: list[str], *args: str) -> bytes:
        assert "--config" in command and "--host" in command
        if args[0] == "image":
            return json.dumps([{"Id": IMAGE, "Config": {"Volumes": None}}]).encode()
        return json.dumps(
            {
                "OSType": "linux",
                "CgroupVersion": "2",
                "MemoryLimit": True,
                "CpuCfsQuota": True,
                "PidsLimit": True,
                "SwapLimit": True,
                "SecurityOptions": ["name=seccomp,profile=builtin"],
            }
        ).encode()

    monkeypatch.setattr(ContainerExecutionBackend, "_inspect", staticmethod(inspect))
    monkeypatch.setattr(ContainerExecutionBackend, "_probe", lambda *_: True)
    backend = ContainerExecutionBackend(IMAGE)
    assert backend.capabilities.isolated
    request = ExecutionRequest(source=SOURCE, entrypoint="f", args=[0])
    command = backend._run_args(request, "test-case", IMAGE)
    for flag in (
        "--read-only",
        "--cap-drop",
        "--security-opt",
        "--memory",
        "--pids-limit",
        "--cpus",
        "--tmpfs",
        "--log-driver",
    ):
        assert flag in command
    for flag, value in (
        ("--network", "none"),
        ("--user", "65534:65534"),
        ("--pull", "never"),
    ):
        assert command[command.index(flag) + 1] == value
    assert (
        "--privileged" not in command
        and "--volume" not in command
        and "--env" not in command
    )


def test_repair_and_regression() -> None:
    candidates = ["def f(x): return 1", "def f(x): return -1", SOURCE]
    responses = {
        key(source, arg): ExecutionResult(status=ExecutionStatus.SUCCESS, value=value)
        for source, values in zip(candidates, [(1, 1), (-1, -1), (1, -1)], strict=True)
        for arg, value in zip([0, -2], values, strict=True)
    }
    verifier = FunctionalVerifier(MockExecutionBackend(responses), "f", CASES)
    request = ModelRequest(
        model_id="mock", messages=[Message(role="user", content="task")]
    )
    result = run_repair(MockProvider({"task": candidates}), verifier, request)
    assert result.stop_reason == "verified"
    assert result.iterations[1].regressed_cases == ["zero"]
    assert result.iterations[-1].verification.valid
    limited = run_repair(
        MockProvider({"task": candidates}), verifier, request, max_repairs=1
    )
    assert limited.stop_reason == "repair_limit"
    assert not limited.iterations[-1].verification.valid
    repeat = run_repair(MockProvider({"task": [candidates[0]] * 2}), verifier, request)
    assert repeat.stop_reason == "repeated_diagnostic"


def test_functional_metrics_with_scripted_outcomes() -> None:
    class ScriptedIsolatedBackend:
        # Simulate isolated runtime observations solely to verify aggregation.
        capabilities = SandboxCapabilities(
            backend="test", available=True, isolated=True
        )

        def execute(self, request: ExecutionRequest) -> ExecutionResult:
            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                value=1 if request.args == [0] else -1,
                duration_seconds=0.2,
            )

    path = Path("benchmarks/tasks/pilot.json")
    tasks, _ = load_tasks(path)
    task = tasks[0].model_copy(
        update={
            "entrypoint": "f",
            "cases": CASES,
            "fixtures": ["def f(", SOURCE],
        }
    )
    # Avoid any deployment during report arithmetic checks.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temp:
        pilot = Path(temp) / "pilot.json"
        pilot.write_text(json.dumps([task.model_dump()]))
        report = summarize(run_benchmark(pilot, 1, ScriptedIsolatedBackend()))
    assert report["pass_at_1"] == 0
    assert report["functional_correctness"] == 1
    assert report["test_pass_rate"] == 1
    assert report["execution_duration_seconds"] == pytest.approx(0.4)


def test_budget_concurrent_and_settlement(tmp_path: Path) -> None:
    ledger = BudgetLedger(
        tmp_path / "budget.sqlite",
        BudgetConfig(
            live_inference_enabled=True,
            total_experiment_budget=Decimal(".10"),
        ),
    )

    def try_reserve(_: int) -> int | None:
        try:
            return ledger.reserve("run", Decimal(".05"), confirmed=True)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=8) as workers:
        booked = [
            item for item in workers.map(try_reserve, range(8)) if item is not None
        ]
    assert len(booked) == 2
    assert ledger.status()["unsettled_upper_bound"] == Decimal(".10")
    ledger.settle(booked[0], Decimal(".01"))
    ledger.settle(booked[0], Decimal(".01"))
    with pytest.raises(ValueError, match="different amount"):
        ledger.settle(booked[0], Decimal(".02"))
    with pytest.raises(ValueError, match="Unknown reservation"):
        ledger.settle(99, Decimal(".02"))
    assert ledger.status()["settled_actual"] == Decimal(".01")
    assert ledger.status()["reserved_total"] == Decimal(".06")
    ledger.reserve("run", Decimal(".04"), confirmed=True)


def test_training_quality_and_contamination(tmp_path: Path) -> None:
    case = {"id": "zero", "status": "success", "passed": True, "duration_seconds": 1}
    record = DatasetRecord.model_validate(
        {
            "id": "x",
            "task_id": "custom",
            "prompt": "Wrapper: Hidden   TASK, example!",
            "model_id": "real-model",
            "provider": "bedrock",
            "quality_score": 0.9,
            "dataset_version": "2",
            "source": "original",
            "provenance": "experiment-1",
            "license": "CC0-1.0",
            "timestamp": datetime.now(UTC),
            "rights_verified": True,
            "consent_verified": True,
            "final_response": SOURCE,
            "repair_history": [
                {
                    "response": {
                        "text": SOURCE,
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                        "latency_seconds": 0.1,
                        "stop_reason": "end",
                    },
                    "verification": {
                        "valid": True,
                        "diagnostics": [],
                        "status": "success",
                        "isolated_execution": True,
                        "cases": [case],
                    },
                }
            ],
        }
    )
    assert record.training_eligible and record.quality_status == "verified"
    good = tmp_path / "good.jsonl"
    export_records([record], good)
    assert load_records(good, set(), set(), training=True) == [record]
    with pytest.raises(ValueError, match="Ineligible"):
        load_records(good, set(), {"hidden task example"}, training=True)
    updates: list[dict[str, object]] = [
        {"provider": "mock"},
        {"model_id": "mock-fixture"},
        {"repair_history": []},
        {"final_response": "changed"},
    ]
    for index, update in enumerate(updates):
        item = record.model_copy(update=update)
        path = tmp_path / f"bad-{index}.jsonl"
        export_records([item], path)
        assert not item.training_eligible
        with pytest.raises(ValueError, match="Ineligible"):
            load_records(path, set(), set(), training=True)


@pytest.mark.parametrize(
    ("state", "process_status", "output", "expected"),
    [
        ({"ExitCode": 0}, 0, b"1", ExecutionStatus.SUCCESS),
        ({"ExitCode": 0}, 0, b"wait", ExecutionStatus.TIMEOUT),
        ({"ExitCode": 0}, 0, b"invalid", ExecutionStatus.FUNCTIONAL_ERROR),
        ({"ExitCode": 0}, 0, b"X" * 8193, ExecutionStatus.RESOURCE_LIMIT),
        (
            {"ExitCode": 137, "OOMKilled": True},
            137,
            b"",
            ExecutionStatus.RESOURCE_LIMIT,
        ),
        ({"ExitCode": 1}, 1, b"", ExecutionStatus.FUNCTIONAL_ERROR),
        (
            {"ExitCode": 78},
            78,
            b"ASTRIX_ISOLATION_UNAVAILABLE",
            ExecutionStatus.FUNCTIONAL_ERROR,
        ),
        (
            {"ExitCode": 78},
            78,
            b"ASTRIX_ISOLATION_UNAVAILABLE",
            ExecutionStatus.SANDBOX_UNAVAILABLE,
        ),
        ({"ExitCode": 0}, 125, b"", ExecutionStatus.INFRASTRUCTURE_ERROR),
    ],
)
def test_docker_transport(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, object],
    process_status: int,
    output: bytes,
    expected: ExecutionStatus,
) -> None:
    import subprocess
    import sys

    real_popen = subprocess.Popen
    cleanup: list[str] = []

    def inspect(command: list[str], *args: str) -> bytes:
        if args[0] == "info":
            return (
                b'{"OSType":"linux","CgroupVersion":"2","MemoryLimit":true,"CpuCfsQuota":true,'
                b'"PidsLimit":true,"SwapLimit":true,"SecurityOptions":["name=seccomp"]}'
            )
        if args[0] == "image":
            return json.dumps([{"Id": IMAGE, "Config": {}}]).encode()
        return json.dumps(state).encode()

    def popen(
        command: list[str], *, stdin: BinaryIO, stdout: int, stderr: int
    ) -> subprocess.Popen[bytes]:
        assert command[-4:-1] == ["start", "--attach", "--interactive"]
        # Static test child stands in for Docker's attach stream. It ignores stdin.
        guard_failed = expected == ExecutionStatus.SANDBOX_UNAVAILABLE
        payload = (
            output
            if guard_failed or state.get("OOMKilled")
            else ISOLATION_READY + output
        )
        return real_popen(
            [
                sys.executable,
                "-c",
                "import time; time.sleep(2)"
                if output == b"wait"
                else f"import sys; sys.stdout.buffer.write({payload!r}); sys.exit({process_status})",
            ],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )

    def remove(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        cleanup.append(command[-1])
        assert command[-3:-1] == ["rm", "-f"]
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(ContainerExecutionBackend, "_inspect", staticmethod(inspect))
    monkeypatch.setattr(ContainerExecutionBackend, "_probe", lambda *_: True)
    backend = ContainerExecutionBackend(IMAGE)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(subprocess, "run", remove)
    limits = (
        ExecutionLimits(timeout_seconds=0.1) if output == b"wait" else ExecutionLimits()
    )
    result = backend.execute(
        ExecutionRequest(source=SOURCE, entrypoint="f", args=[0], limits=limits)
    )
    assert result.status == expected
    assert (result.value == 1) is (expected == ExecutionStatus.SUCCESS)
    assert len(cleanup) == 1 and cleanup[0].startswith("astrix-")


def test_multifile_bundle() -> None:
    bundle = {"solution": "from helper import f", "helper": SOURCE}
    request = ExecutionRequest(
        source=bundle["solution"], entrypoint="f", args=[0], modules={"helper": SOURCE}
    )
    backend = MockExecutionBackend(
        {
            request.model_dump_json(): ExecutionResult(
                status=ExecutionStatus.SUCCESS, value=1
            )
        }
    )
    verifier = FunctionalVerifier(backend, "f", CASES[:1], multi_file=True)
    assert verifier.verify(VerificationRequest(source=json.dumps(bundle))).valid
    bad = {"solution": SOURCE, "../helper": SOURCE}
    assert verifier.verify(VerificationRequest(source=json.dumps(bad))).status == (
        ExecutionStatus.SYNTAX_ERROR
    )
