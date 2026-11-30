"""Opt-in tests against a real Docker daemon using only repository-owned fixtures."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from astrix_research.benchmark import load_tasks, run_benchmark, summarize
from astrix_research.execution import (
    ContainerExecutionBackend,
    ExecutionLimits,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
)

PILOT = Path("benchmarks/tasks/pilot.json")


@pytest.fixture(scope="module")
def docker_backend() -> ContainerExecutionBackend:
    image = os.environ.get("ASTRIX_TEST_SANDBOX_IMAGE", "")
    mandatory = os.environ.get("ASTRIX_REQUIRE_DOCKER") == "1"
    if image:
        backend = ContainerExecutionBackend(image)
        if backend.capabilities.isolated:
            return backend
    message = (
        "Docker is missing required isolation or the trusted image preflight failed."
    )
    if mandatory:
        pytest.fail(message)
    pytest.skip(message)


def containers() -> set[str]:
    output = subprocess.check_output(
        [
            "docker",
            "--host=unix:///var/run/docker.sock",
            "ps",
            "-aq",
            "--filter",
            "name=astrix-",
        ],
        text=True,
        timeout=10,
    )
    return set(output.splitlines())


@pytest.fixture(autouse=True)
def check_cleanup(docker_backend: ContainerExecutionBackend) -> object:
    before = containers()
    yield
    assert not containers() - before, "A sandbox container survived the test."


def write_report(name: str, report: object) -> None:
    report_dir = os.environ.get("ASTRIX_SANDBOX_REPORT_DIR")
    if report_dir:
        path = Path(report_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{name}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


def execute_probe(
    backend: ContainerExecutionBackend,
    source: str,
    timeout: float = 8,
) -> ExecutionResult:
    return backend.execute(
        ExecutionRequest(
            source=source,
            entrypoint="probe",
            args=[],
            limits=ExecutionLimits(timeout_seconds=timeout),
        )
    )


CPU = """
import time
from pathlib import Path
def probe():
    stats = Path('/sys/fs/cgroup/cpu.stat')
    def throttled():
        return int(dict(line.split() for line in stats.read_text().splitlines())['nr_throttled'])
    before = throttled()
    end = time.process_time() + 0.45
    while time.process_time() < end:
        pass
    return throttled() > before
"""

PIDS = """
from threading import Event, Thread
def probe():
    barrier = Event()
    workers = []
    try:
        for _ in range(24):
            worker = Thread(target=barrier.wait)
            worker.start()
            workers.append(worker)
    except RuntimeError:
        return len(workers)
    finally:
        barrier.set()
        for worker in workers:
            worker.join()
    return -1
"""

NETWORK = """
import errno, socket
def probe():
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex(('192.0.2.1', 443)) == errno.ENETUNREACH
"""


def test_kernel_limits_and_deadline(docker_backend: ContainerExecutionBackend) -> None:
    probes = {
        "cpu": execute_probe(docker_backend, CPU),
        "memory": execute_probe(
            docker_backend, "def probe(): return len(bytearray(192*1024*1024))"
        ),
        "pids": execute_probe(docker_backend, PIDS),
        "network": execute_probe(docker_backend, NETWORK),
        "timeout": execute_probe(
            docker_backend, "import time\ndef probe(): time.sleep(12)", timeout=2
        ),
        "output": execute_probe(docker_backend, "def probe(): return 'a' * 16000"),
    }
    write_report(
        "isolation",
        {
            "backend": docker_backend.capabilities.model_dump(mode="json"),
            "probes": {
                name: result.model_dump(mode="json") for name, result in probes.items()
            },
        },
    )
    assert (
        probes["cpu"].status == ExecutionStatus.SUCCESS and probes["cpu"].value is True
    )
    assert probes["memory"].status == ExecutionStatus.RESOURCE_LIMIT
    assert (
        probes["pids"].status == ExecutionStatus.SUCCESS and probes["pids"].value == 15
    )
    assert (
        probes["network"].status == ExecutionStatus.SUCCESS
        and probes["network"].value is True
    )
    assert probes["timeout"].status == ExecutionStatus.TIMEOUT
    assert probes["timeout"].duration_seconds < 10
    assert probes["output"].status == ExecutionStatus.RESOURCE_LIMIT


def test_reference_pilot(docker_backend: ContainerExecutionBackend) -> None:
    tasks, _ = load_tasks(PILOT)
    assert len(tasks) == 30 and sum(len(task.cases) for task in tasks) == 95
    run = run_benchmark(PILOT, 3, docker_backend)
    report = summarize(run)
    write_report("reference-run", run.model_dump(mode="json"))
    write_report("reference-metrics", report)
    assert report["provider"] == "mock"
    assert report["final_statuses"] == {"success": 30}
    assert (
        sum(len(task.repair.iterations[-1].verification.cases) for task in run.results)
        == 95
    )
    assert report["pass_at_1"] == pytest.approx(29 / 30)
    assert report["functional_correctness"] == 1
    assert report["test_pass_rate"] == 1
    assert report["regression_rate"] is None


def test_wrong_references_and_regression(
    docker_backend: ContainerExecutionBackend, tmp_path: Path
) -> None:
    tasks, _ = load_tasks(PILOT)
    task = next(task for task in tasks if task.id == "ceil-pages")
    # First fixture misses all nonempty inputs. Second fixes those but regresses
    # empty input. The real reference then passes all three.
    task.fixtures = [
        "def pages(total, size): return 0",
        "def pages(total, size): return max(1, (total+size-1)//size)",
        task.fixtures[-1],
    ]
    path = tmp_path / "repair.json"
    path.write_text(json.dumps([task.model_dump()]), encoding="utf-8")
    broken = run_benchmark(path, 0, docker_backend)
    broken_report = summarize(broken)
    repaired = run_benchmark(path, 3, docker_backend)
    repaired_report = summarize(repaired)
    write_report(
        "negative-and-repair",
        {
            "broken": broken_report,
            "repaired": repaired_report,
            "repaired_run": repaired.model_dump(mode="json"),
        },
    )
    assert broken_report["pass_at_1"] == 0
    assert broken_report["functional_correctness"] == 0
    assert broken_report["test_pass_rate"] == pytest.approx(1 / 3)
    iterations = repaired.results[0].repair.iterations
    assert [step.verification.status for step in iterations] == [
        ExecutionStatus.FUNCTIONAL_ERROR,
        ExecutionStatus.FUNCTIONAL_ERROR,
        ExecutionStatus.SUCCESS,
    ]
    assert iterations[1].regressed_cases == [task.cases[0].id]
    assert repaired_report["pass_at_1"] == 0
    assert repaired_report["functional_correctness"] == 1
    assert repaired_report["test_pass_rate"] == 1
    assert repaired_report["regression_rate"] == pytest.approx(0.5)
