"""Restricted execution of candidate functions with the test oracle outside the container."""

import json
import os
import re
import selectors
import subprocess
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic
from typing import Protocol
from uuid import uuid4

from pydantic import Field, JsonValue

from .config import StrictModel


class ExecutionStatus(StrEnum):
    SUCCESS = "success"
    SYNTAX_ERROR = "syntax_error"
    FUNCTIONAL_ERROR = "functional_error"
    SECURITY_REJECTION = "security_rejection"
    TIMEOUT = "timeout"
    RESOURCE_LIMIT = "resource_limit"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    SANDBOX_UNAVAILABLE = "sandbox_unavailable"


class ExecutionLimits(StrictModel):
    timeout_seconds: float = Field(default=8, gt=0, le=30)
    memory_mb: int = Field(default=128, ge=32, le=256)
    output_bytes: int = Field(default=8192, ge=32, le=65536)


class ExecutionRequest(StrictModel):
    source: str = Field(max_length=100_000)
    entrypoint: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    args: list[JsonValue]
    modules: dict[str, str] = Field(default_factory=dict)
    limits: ExecutionLimits = Field(default_factory=ExecutionLimits)


class ExecutionResult(StrictModel):
    status: ExecutionStatus
    value: JsonValue = None
    duration_seconds: float = Field(default=0, ge=0)


class SandboxCapabilities(StrictModel):
    backend: str
    available: bool
    isolated: bool
    image_id: str | None = None


class SandboxError(RuntimeError):
    def __init__(self, status: ExecutionStatus) -> None:
        self.status = status
        super().__init__(status.value)


class ExecutionBackend(Protocol):
    capabilities: SandboxCapabilities

    def execute(self, request: ExecutionRequest) -> ExecutionResult: ...


class MockExecutionBackend:
    capabilities = SandboxCapabilities(backend="mock", available=True, isolated=False)

    def __init__(self, responses: Mapping[str, ExecutionResult]) -> None:
        self.responses = responses

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        return self.responses.get(
            request.model_dump_json(),
            ExecutionResult(status=ExecutionStatus.INFRASTRUCTURE_ERROR),
        )


# Trusted bootstrap. The candidate receives its own source and one input.
# Expected values and the other test cases are never passed to the runtime.
ISOLATION_FAILURE = b"ASTRIX_ISOLATION_UNAVAILABLE"
ISOLATION_READY = b"ASTRIX_ISOLATION_READY\n"
BOOTSTRAP = """import json, os, sys
from pathlib import Path

def verify_isolation(memory):
    root = Path('/sys/fs/cgroup')
    quota, period = map(int, (root / 'cpu.max').read_text().split())
    if period <= 0 or quota * 2 != period:
        raise ValueError('CPU quota')
    for name, value in (('memory.max', memory), ('memory.swap.max', 0), ('pids.max', 16)):
        if int((root / name).read_text()) != value:
            raise ValueError(name)
    if {device.name for device in Path('/sys/class/net').iterdir()} != {'lo'}:
        raise ValueError('network namespace')
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
    if (os.getuid(), os.geteuid(), os.getgid(), os.getegid()) != (65534,) * 4:
        raise ValueError('user')
    if not (os.statvfs('/').f_flag & os.ST_RDONLY):
        raise ValueError('root filesystem')
    scratch_flags = os.statvfs('/scratch').f_flag
    scratch_required = os.ST_NOEXEC | os.ST_NOSUID | os.ST_NODEV
    if scratch_flags & scratch_required != scratch_required or scratch_flags & os.ST_RDONLY:
        raise ValueError('scratch mount')
    if any(int(status[name], 16) for name in ('CapEff', 'CapPrm', 'CapBnd', 'CapAmb')):
        raise ValueError('capabilities')
    if status['NoNewPrivs'].strip() != '1' or status['Seccomp'].strip() != '2':
        raise ValueError('process restrictions')

try:
    verify_isolation(int(sys.argv[1]))
except (OSError, ValueError, KeyError):
    print('ASTRIX_ISOLATION_UNAVAILABLE', flush=True)
    sys.exit(78)

print("ASTRIX_ISOLATION_READY", flush=True)
request = json.load(sys.stdin)
for name, source in request['modules'].items():
    if not name.isascii() or not name.isidentifier():
        raise ValueError('Invalid module name')
    Path(name + '.py').write_text(source, encoding='utf-8')
sys.path.append('/scratch')
scope = {'__name__': 'candidate'}
exec(compile(request['source'], '<candidate>', 'exec'), scope)
answer = scope[request['entrypoint']](*request['args'])
print(json.dumps(answer, allow_nan=False))
"""


class ContainerExecutionBackend:
    def __init__(self, image: str, socket: Path = Path("/var/run/docker.sock")) -> None:
        self.capabilities = SandboxCapabilities(
            backend="docker", available=False, isolated=False
        )
        self.socket = socket
        # Require an immutable, locally provisioned trusted image ID.
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            return
        try:
            with TemporaryDirectory() as config:
                command = self._command(config)
                info = json.loads(
                    self._inspect(command, "info", "--format", "{{json .}}")
                )
                if (
                    info.get("OSType") != "linux"
                    or info.get("CgroupVersion") != "2"
                    or not all(
                        info.get(key) is True
                        for key in (
                            "MemoryLimit",
                            "CpuCfsQuota",
                            "PidsLimit",
                            "SwapLimit",
                        )
                    )
                ):
                    return
                if not any(
                    "seccomp" in entry for entry in info.get("SecurityOptions", [])
                ):
                    return
                metadata = json.loads(
                    self._inspect(command, "image", "inspect", image)
                )[0]
                if metadata["Id"] != image or metadata["Config"].get("Volumes"):
                    return
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):
            return
        if not self._probe(image):
            return
        self.capabilities = SandboxCapabilities(
            backend="docker", available=True, isolated=True, image_id=image
        )

    def _probe(self, image: str) -> bool:
        request = ExecutionRequest(
            source="def probe(): return True", entrypoint="probe", args=[]
        )
        result = self._execute(request, image)
        return result.status == ExecutionStatus.SUCCESS and result.value is True

    def _command(self, config: str) -> list[str]:
        return ["docker", "--config", config, "--host", f"unix://{self.socket}"]

    @staticmethod
    def _inspect(command: list[str], *args: str) -> bytes:
        return subprocess.check_output(
            [*command, *args], stderr=subprocess.DEVNULL, timeout=5
        )

    def _run_args(self, request: ExecutionRequest, name: str, image: str) -> list[str]:
        memory = f"{request.limits.memory_mb}m"
        return [
            "create",
            "--name",
            name,
            "--pull",
            "never",
            "--network",
            "none",
            "--user",
            "65534:65534",
            "--read-only",
            "--ipc",
            "private",
            "--cgroupns",
            "private",
            "--tmpfs",
            "/scratch:rw,noexec,nosuid,nodev,size=8m,mode=1777",
            "--workdir",
            "/scratch",
            "--cpus",
            "0.5",
            "--memory",
            memory,
            "--memory-swap",
            memory,
            "--pids-limit",
            "16",
            "--ulimit",
            "nofile=64:64",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--log-driver",
            "none",
            "--interactive",
            "--entrypoint",
            "/usr/local/bin/python",
            image,
            "-I",
            "-B",
            "-c",
            BOOTSTRAP,
            str(request.limits.memory_mb * 1024 * 1024),
        ]

    @staticmethod
    def _read(process: subprocess.Popen[bytes], maximum: int, deadline: float) -> bytes:
        assert process.stdout is not None
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            output = bytearray()
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise SandboxError(ExecutionStatus.TIMEOUT)
                chunk = os.read(
                    process.stdout.fileno(), min(4096, maximum + 1 - len(output))
                )
                if not chunk:
                    return bytes(output)
                output.extend(chunk)
                if len(output) > maximum:
                    raise SandboxError(ExecutionStatus.RESOURCE_LIMIT)

    def _evaluate(
        self, request: ExecutionRequest, command: list[str], name: str, image: str
    ) -> JsonValue:
        started = monotonic()
        self._inspect(command, *self._run_args(request, name, image))
        deadline = started + request.limits.timeout_seconds
        if monotonic() >= deadline:
            raise SandboxError(ExecutionStatus.TIMEOUT)
        with TemporaryFile() as payload:
            payload.write(request.model_dump_json(exclude={"limits"}).encode())
            payload.seek(0)
            with subprocess.Popen(
                [*command, "start", "--attach", "--interactive", name],
                stdin=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as process:
                try:
                    output = self._read(
                        process,
                        request.limits.output_bytes + len(ISOLATION_READY),
                        deadline,
                    )
                    try:
                        status = process.wait(timeout=max(0, deadline - monotonic()))
                    except subprocess.TimeoutExpired:
                        raise SandboxError(ExecutionStatus.TIMEOUT) from None
                finally:
                    if process.poll() is None:
                        process.kill()
        state = json.loads(
            self._inspect(command, "inspect", "--format", "{{json .State}}", name)
        )
        if state.get("OOMKilled"):
            raise SandboxError(ExecutionStatus.RESOURCE_LIMIT)
        if state.get("Error") or state.get("ExitCode") != status:
            raise SandboxError(ExecutionStatus.INFRASTRUCTURE_ERROR)
        if status == 78 and output.strip() == ISOLATION_FAILURE:
            raise SandboxError(ExecutionStatus.SANDBOX_UNAVAILABLE)
        if not output.startswith(ISOLATION_READY):
            raise SandboxError(ExecutionStatus.INFRASTRUCTURE_ERROR)
        if status:
            raise SandboxError(ExecutionStatus.FUNCTIONAL_ERROR)
        try:
            answer: JsonValue = json.loads(output[len(ISOLATION_READY) :])
            json.dumps(answer, allow_nan=False)
            return answer
        except (ValueError, RecursionError):
            raise SandboxError(ExecutionStatus.FUNCTIONAL_ERROR) from None

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        image = self.capabilities.image_id
        if not self.capabilities.isolated or image is None:
            return ExecutionResult(status=ExecutionStatus.SANDBOX_UNAVAILABLE)
        return self._execute(request, image)

    def _execute(self, request: ExecutionRequest, image: str) -> ExecutionResult:
        started = monotonic()
        name = f"astrix-{uuid4().hex}"
        value = None
        with TemporaryDirectory() as config:
            command = self._command(config)
            try:
                value = self._evaluate(request, command, name, image)
                status = ExecutionStatus.SUCCESS
            except SandboxError as exc:
                status = exc.status
            except (OSError, subprocess.SubprocessError, ValueError):
                status = ExecutionStatus.INFRASTRUCTURE_ERROR
            finally:
                try:
                    cleanup = subprocess.run(
                        [*command, "rm", "-f", name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=5,
                        check=False,
                    )
                    if (
                        cleanup.returncode
                        and b"No such container" not in cleanup.stderr
                    ):
                        status = ExecutionStatus.INFRASTRUCTURE_ERROR
                        value = None
                except (OSError, subprocess.SubprocessError):
                    status = ExecutionStatus.INFRASTRUCTURE_ERROR
                    value = None
        return ExecutionResult(
            status=status, value=value, duration_seconds=monotonic() - started
        )
