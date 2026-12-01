"""Paired evaluation with a manual, integrity-checked inference/verification handoff."""

import argparse
import base64
import csv
import fcntl
import gzip
import hashlib
import itertools
import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from .aws import guarded_bedrock, quote
from .benchmark import Task, load_tasks
from .budget import BudgetLedger
from .config import ModelConfig, Settings, StrictModel, load_yaml
from .datasets import SECRET
from .execution import ContainerExecutionBackend, ExecutionBackend, ExecutionStatus
from .functional import FunctionalVerifier
from .providers import (
    InferenceConfig,
    Message,
    MockProvider,
    ModelRequest,
    ModelResponse,
    ProviderError,
)
from .verification import VerificationRequest, VerificationResult

PILOT = Path("benchmarks/tasks/pilot.json")
MODEL = Path("configs/models/qwen3-coder-next.yaml")
SETTINGS = Path("configs/default.yaml")
CAPS = {1: Decimal(".10"), 5: Decimal(1), 30: Decimal(5)}
UNKNOWN = {ExecutionStatus.INFRASTRUCTURE_ERROR, ExecutionStatus.SANDBOX_UNAVAILABLE}


class Plan(StrictModel):
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[a-f0-9]{32}$")
    provider: Literal["mock", "bedrock"] = "mock"
    model: str
    model_version: str = Field(min_length=1)
    benchmark_sha256: str
    benchmark_version: Literal[2] = 2
    prompt_version: Literal[1] = 1
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    count: Literal[1, 5, 30]
    repairs: int = Field(default=3, ge=0, le=3)
    config: InferenceConfig
    input_bound: int = Field(ge=1, le=131072)
    model_config_sha256: str


class Attempt(StrictModel):
    task: str
    index: int = Field(ge=0, le=3)
    response: ModelResponse | None = None
    error: str | None = None
    cost: Decimal | None = None
    feedback: VerificationResult | None = None
    held_out: VerificationResult | None = None


class Journal(StrictModel):
    schema_version: Literal[1] = 1
    plan: Plan
    attempts: list[Attempt] = Field(default_factory=list, max_length=120)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def encoded_journal(journal: Journal) -> bytes:
    lines = [journal.model_dump_json(exclude={"attempts"})]
    lines.extend(item.model_dump_json() for item in journal.attempts)
    body = ("\n".join(lines) + "\n").encode()
    if len(body) > 24_000_000 or SECRET.search(body.decode()):
        raise ValueError(
            "Artifact exceeds size limit or contains a possible credential."
        )
    return body + json.dumps({"sha256": digest(body)}).encode() + b"\n"


def pack(journal: Journal) -> str:
    return base64.b64encode(gzip.compress(encoded_journal(journal), mtime=0)).decode()


def split_for_dispatch(journal: Journal, directory: Path, limit: int = 60_000) -> None:
    tasks = tasks_for(journal)
    directory.mkdir(parents=True, exist_ok=False)
    current: list[Attempt] = []
    batches = []
    for task in tasks:
        history = [item for item in journal.attempts if item.task == task.id]
        if not history:
            continue
        if len(pack(Journal(plan=journal.plan, attempts=[*current, *history]))) > limit:
            if (
                not current
                or len(pack(Journal(plan=journal.plan, attempts=history))) > limit
            ):
                raise ValueError(
                    "A task exceeds the dispatch limit. Use a dedicated sandbox worker."
                )
            batches.append(current)
            current = []
        current.extend(history)
    if current:
        batches.append(current)
    for index, batch in enumerate(batches, 1):
        (directory / f"batch-{index:02}.txt").write_text(
            pack(Journal(plan=journal.plan, attempts=batch)), encoding="ascii"
        )


def merge_results(journal: Journal, returned: list[Journal]) -> None:
    tasks = {task.id: task for task in tasks_for(journal)}
    updates: dict[tuple[str, int], Attempt] = {}
    originals = {(item.task, item.index): item for item in journal.attempts}
    for shard in returned:
        tasks_for(shard)
        if journal.plan != shard.plan:
            raise ValueError("Returned batch belongs to a different experiment.")
        for item in shard.attempts:
            key = (item.task, item.index)
            original = originals.get(key)
            if (
                original is None
                or key in updates
                or original.model_dump(exclude={"feedback", "held_out"})
                != item.model_dump(exclude={"feedback", "held_out"})
            ):
                raise ValueError(
                    "Returned batch changes or duplicates an inference attempt."
                )
            task = tasks[item.task]
            for previous, result, expected in (
                (original.feedback, item.feedback, task.cases[:-1]),
                (original.held_out, item.held_out, task.cases[-1:]),
            ):
                if result is not None and result.status not in UNKNOWN:
                    case_ids = [case.id for case in result.cases]
                    if (
                        original.response is None
                        or result.status is None
                        or result.valid != (result.status == ExecutionStatus.SUCCESS)
                        or (case_ids and case_ids != [case.id for case in expected])
                        or (
                            result.valid
                            and (
                                not case_ids
                                or not all(
                                    case.passed is True
                                    and case.status == ExecutionStatus.SUCCESS
                                    for case in result.cases
                                )
                            )
                        )
                    ):
                        raise ValueError(
                            "Returned verification does not match the planned cases."
                        )
                if (
                    previous is not None
                    and previous.status not in UNKNOWN
                    and previous != result
                ):
                    raise ValueError("Returned batch changes a completed verification.")
                if (
                    journal.plan.provider == "bedrock"
                    and result is not None
                    and result.cases
                    and result.status not in UNKNOWN
                    and not result.isolated_execution
                ):
                    raise ValueError(
                        "Live functional results require an isolated evaluator."
                    )
            updates[key] = item
    journal.attempts = [
        updates.get((item.task, item.index), item) for item in journal.attempts
    ]


def save(path: Path, journal: Journal) -> None:
    data = encoded_journal(journal)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path: Path) -> Journal:
    with path.open("rb") as stream:
        data = stream.read(24_000_100)
    if len(data) >= 24_000_100 or SECRET.search(data.decode()):
        raise ValueError(
            "Artifact exceeds size limit or contains a possible credential."
        )
    lines = data.splitlines(keepends=True)
    if len(lines) < 2 or json.loads(lines[-1]) != {
        "sha256": digest(b"".join(lines[:-1]))
    }:
        raise ValueError("Artifact checksum mismatch.")
    journal = Journal.model_validate_json(lines[0])
    if journal.attempts:
        raise ValueError("Invalid artifact header.")
    journal.attempts = [Attempt.model_validate_json(line) for line in lines[1:-1]]
    if any(
        item.response is not None
        and (len(item.response.text) > 100_000 or SECRET.search(item.response.text))
        for item in journal.attempts
    ):
        raise ValueError(
            "Artifact contains an oversized candidate or a possible credential."
        )
    if len(journal.attempts) > 120:
        raise ValueError("Too many attempts.")
    return journal


def revision() -> str:
    try:
        root = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not root or Path(root).resolve() != Path.cwd():
            raise ValueError("Run evaluation from the root of the Git checkout.")
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD^{commit}"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        raise ValueError(
            "Evaluation requires a Git checkout with commit metadata. "
            "A GitHub ZIP has no .git directory. Follow docs/colab.md."
        ) from None
    return commit


def tasks_for(journal: Journal) -> list[Task]:
    tasks, sha = load_tasks(PILOT)
    if journal.plan.benchmark_sha256 != sha or journal.plan.commit != revision():
        raise ValueError("Artifact requires the original benchmark and source commit.")
    tasks = tasks[: journal.plan.count]
    selected = {task.id for task in tasks}
    indices: dict[str, int] = {}
    for attempt in journal.attempts:
        if (
            attempt.task not in selected
            or attempt.index != indices.get(attempt.task, 0)
            or attempt.index > journal.plan.repairs
            or (attempt.response is None) == (attempt.error is None)
        ):
            raise ValueError("Invalid attempt sequence.")
        indices[attempt.task] = attempt.index + 1
    return tasks


def request_for(plan: Plan, task: Task, last: Attempt | None) -> ModelRequest:
    messages = [Message(role="user", content=task.prompt())]
    if last and last.feedback and last.response:
        codes = sorted({item.code for item in last.feedback.diagnostics})
        # Only codes from the diagnostic verifier leave the runner.
        allowed = {
            "invalid_bundle",
            "python_syntax",
            "unsupported_source",
            "functional_error",
            "security_rejection",
            "timeout",
            "resource_limit",
            "syntax_error",
        }
        failed = sum(case.passed is False for case in last.feedback.cases)
        messages.extend(
            [
                Message(role="assistant", content=last.response.text),
                Message(
                    role="user",
                    content=f"Revise using the original output format. "
                    f"Diagnostic codes: {', '.join(code for code in codes if code in allowed)}. "
                    f"Failed diagnostic checks: {failed}.",
                ),
            ]
        )
    return ModelRequest(model_id=plan.model, messages=messages, config=plan.config)


def pending(history: list[Attempt], repairs: int) -> bool:
    if not history:
        return True
    last = history[-1]
    result = last.feedback
    if (
        last.error
        or result is None
        or result.valid
        or result.status in UNKNOWN
        or last.index >= repairs
    ):
        return False
    signature = (
        result.status,
        tuple(case.id for case in result.cases if case.passed is False),
    )
    return not any(
        item.feedback
        and signature
        == (
            item.feedback.status,
            tuple(case.id for case in item.feedback.cases if case.passed is False),
        )
        for item in history[:-1]
    )


def estimate(plan: Plan, model: ModelConfig) -> Decimal:
    amount = quote(model, plan.input_bound, plan.config.max_output_tokens).amount
    return amount * plan.count * (1 + plan.repairs)


def generate(
    path: Path,
    journal: Journal,
    *,
    confirmation: str = "",
    region_verified: bool = False,
) -> None:
    tasks = tasks_for(journal)
    plan = journal.plan
    provider = None
    model = load_yaml(MODEL, ModelConfig)
    if plan.provider == "bedrock":
        projected = estimate(plan, model)
        if confirmation != plan.id or projected > CAPS[plan.count]:
            raise ValueError(
                f"Upper estimate USD {projected}; cap USD {CAPS[plan.count]}. Confirm using the experiment ID."
            )
        if (
            digest(MODEL.read_bytes()) != plan.model_config_sha256
            or plan.model != model.model_id
            or plan.config.temperature != model.temperature
            or plan.config.max_output_tokens != model.max_output_tokens
            or plan.config.retries
        ):
            raise ValueError(
                "Model configuration changed or artifact requests unsupported inference settings."
            )
        settings = load_yaml(SETTINGS, Settings)
        ledger = BudgetLedger(
            Path("artifacts/budget.sqlite"),
            settings.budget.model_copy(
                update={
                    "max_single_experiment_cost": min(
                        CAPS[plan.count], settings.budget.max_single_experiment_cost
                    ),
                }
            ),
        )

        def bound(request: ModelRequest) -> int:
            size = sum(len(message.content.encode()) for message in request.messages)
            if size + 1024 > plan.input_bound:
                raise ValueError(
                    "Prompt exceeds the configured conservative input allowance."
                )
            return plan.input_bound

        provider = guarded_bedrock(
            model,
            ledger,
            plan.id,
            bound,
            confirmed=True,
            region_access_verified=region_verified,
        )
    for task in tasks:
        history = [item for item in journal.attempts if item.task == task.id]
        if not pending(history, plan.repairs):
            continue
        index = len(history)
        request = request_for(plan, task, history[-1] if history else None)
        active = provider
        if active is None:
            # Most references are intentionally one-shot. Repeat the final fixture if needed.
            active_mock = MockProvider(
                {task.prompt(): [task.fixtures[min(index, len(task.fixtures) - 1)]]}
            )
        attempt = Attempt(task=task.id, index=index, error="interrupted")
        journal.attempts.append(attempt)
        save(path, journal)
        try:
            response = (
                active.generate(request) if active else active_mock.generate(request)
            )
            if len(response.text) > 100_000 or SECRET.search(response.text):
                attempt.error = "candidate_rejected"
            else:
                attempt.response = response
                attempt.error = None
                attempt.cost = (
                    quote(
                        model, response.usage.input_tokens, response.usage.output_tokens
                    ).amount
                    if provider
                    else Decimal(0)
                )
        except ProviderError as exc:
            attempt.error = exc.kind.value
            save(path, journal)
            if provider:
                return
        except ValueError:
            attempt.error = "request_blocked"
            save(path, journal)
            return
        save(path, journal)


def evaluate(journal: Journal, backend: ExecutionBackend) -> None:
    tasks = {task.id: task for task in tasks_for(journal)}
    if not backend.capabilities.isolated and (
        journal.plan.provider != "mock" or backend.capabilities.backend != "mock"
    ):
        raise ValueError("A compatible isolated runtime is required.")
    for attempt in journal.attempts:
        if attempt.response is None:
            continue
        task = tasks[attempt.task]
        assert task.entrypoint is not None
        request = VerificationRequest(source=attempt.response.text)
        for field, cases in (
            ("feedback", task.cases[:-1]),
            ("held_out", task.cases[-1:]),
        ):
            previous = getattr(attempt, field)
            if previous is None or previous.status in UNKNOWN:
                result = FunctionalVerifier(
                    backend,
                    task.entrypoint,
                    cases,
                    multi_file=task.category == "multi_file",
                ).verify(request)
                setattr(attempt, field, result)


def comparison(journal: Journal) -> dict[str, object]:
    tasks = tasks_for(journal)
    histories = [
        [item for item in journal.attempts if item.task == task.id] for task in tasks
    ]
    first = [items[0] for items in histories if items]
    final = [items[-1] for items in histories if items]

    def measured(attempts: list[Attempt]) -> list[VerificationResult]:
        return [
            item.held_out
            for item in attempts
            if item.held_out is not None and item.held_out.status not in UNKNOWN
        ]

    def ratio(a: int, b: int) -> float | None:
        return a / b if b else None

    initial = measured(first)
    pass_at_one = ratio(sum(item.valid for item in initial), len(initial))

    def metrics(
        chosen: list[Attempt], spent: list[Attempt], repair: bool
    ) -> dict[str, object]:
        results = measured(chosen)
        cases = [
            case
            for result in results
            for case in result.cases
            if case.passed is not None
        ]
        pairs = [
            (a.held_out, b.held_out)
            for history in histories
            for a, b in (itertools.pairwise(history) if repair else [])
            if a.held_out is not None
            and b.held_out is not None
            and a.held_out.status not in UNKNOWN
            and b.held_out.status not in UNKNOWN
        ]
        comparisons = [(a, b) for a, b in pairs if a.valid]
        successes = sum(result.valid for result in results)
        responses = [
            attempt.response for attempt in spent if attempt.response is not None
        ]
        costs = [item.cost for item in spent if item.cost is not None]
        cost = sum(costs, Decimal(0)) if len(costs) == len(spent) and costs else None
        failed_initial = [
            (a.held_out, b.held_out)
            for a, b in zip(first, final, strict=True)
            if repair
            and a.held_out
            and b.held_out
            and not a.held_out.valid
            and a.held_out.status not in UNKNOWN
            and b.held_out.status not in UNKNOWN
        ]
        return {
            "pass_at_1": pass_at_one,
            "syntax_validity": ratio(
                sum(result.syntax_valid is True for result in results), len(results)
            ),
            "functional_correctness": ratio(successes, len(results)),
            "final_task_success": successes if results else None,
            "evaluable_tasks": len(results),
            "test_pass_rate": ratio(
                sum(case.passed is True for case in cases), len(cases)
            ),
            "repair_success_rate": ratio(
                sum(b.valid for _, b in failed_initial), len(failed_initial)
            ),
            "regression_rate": ratio(
                sum(not b.valid for _, b in comparisons), len(comparisons)
            ),
            "average_repair_iterations": ratio(len(spent) - len(first), len(first)),
            "input_tokens": sum(r.usage.input_tokens for r in responses)
            if responses
            else None,
            "output_tokens": sum(r.usage.output_tokens for r in responses)
            if responses
            else None,
            "latency_seconds": sum(r.latency_seconds for r in responses)
            if responses
            else None,
            "execution_seconds": sum(
                c.duration_seconds
                for item in spent
                for result in (
                    [item.feedback, item.held_out] if repair else [item.held_out]
                )
                if result
                for c in result.cases
            )
            if cases
            else None,
            "estimated_cost_usd": str(cost) if cost is not None else None,
            "cost_per_success_usd": str(cost / successes)
            if cost is not None and successes
            else None,
        }

    vanilla = metrics(first, first, False)
    enhanced = metrics(final, journal.attempts, True)
    # Deltas use only tasks with both outcomes available.
    paired = [
        (a.held_out, b.held_out)
        for a, b in zip(first, final, strict=True)
        if measured([a]) and measured([b]) and a.held_out and b.held_out
    ]
    base = ratio(sum(a.valid for a, _ in paired), len(paired))
    end = ratio(sum(b.valid for _, b in paired), len(paired))
    delta = end - base if end is not None and base is not None else None
    unfinished = any(
        pending(h, journal.plan.repairs)
        or (
            h
            and h[-1].response
            and (
                h[-1].held_out is None
                or h[-1].held_out.status in UNKNOWN
                or h[-1].feedback is None
                or h[-1].feedback.status in UNKNOWN
            )
        )
        for h in histories
    )
    return {
        "plan": journal.plan.model_dump(mode="json"),
        "status": "in_progress" if unfinished else "completed",
        "failed_requests": [
            {"task": item.task, "index": item.index, "error": item.error}
            for item in journal.attempts
            if item.error
        ],
        "model_weights_changed": False,
        "paired_tasks": len(paired),
        "absolute_improvement": delta,
        "relative_improvement": delta / base if delta is not None and base else None,
        "vanilla": vanilla,
        "enhanced": enhanced,
    }


def write_reports(directory: Path, report: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    modes = [report["vanilla"], report["enhanced"]]
    assert all(isinstance(mode, dict) for mode in modes)
    vanilla, enhanced = modes
    assert isinstance(vanilla, dict) and isinstance(enhanced, dict)
    rows = [(key, value, enhanced[key]) for key, value in vanilla.items()]
    with (directory / "comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "vanilla", "enhanced"])
        writer.writerows(rows)
    table = ["| Metric | Vanilla | Enhanced |", "|---|---:|---:|"]
    table.extend(
        f"| {key} | {a if a is not None else '—'} | {b if b is not None else '—'} |"
        for key, a, b in rows
    )
    plan = report["plan"]
    assert isinstance(plan, dict)
    heading = f"# Paired evaluation\n\nProvider **{plan['provider']}**. Status **{report['status']}**. Model weights unchanged."
    (directory / "comparison.md").write_text(
        heading + f"\n\nPaired absolute improvement {report['absolute_improvement']}. "
        f"Relative improvement {report['relative_improvement']}.\n\n"
        + "\n".join(table)
        + "\n",
        encoding="utf-8",
    )


@contextmanager
def journal_lock(path: Path) -> Iterator[None]:
    lock = path.resolve().with_suffix(path.suffix + ".lock")
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                "Another operation is updating this experiment journal."
            ) from None
        yield


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "operation",
        choices=[
            "init",
            "estimate",
            "generate",
            "evaluate",
            "report",
            "split",
            "merge",
        ],
    )
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--count", type=int, choices=list(CAPS), default=1)
    parser.add_argument("--provider", choices=["mock", "bedrock"], default="mock")
    parser.add_argument("--model-version", default="fixture-v2")
    parser.add_argument("--input-bound", type=int, default=8192)
    parser.add_argument("--confirm", default="")
    parser.add_argument("--region-verified", action="store_true")
    parser.add_argument("--image", default="")
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/comparison"))
    parser.add_argument("--results", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    try:
        mutating = args.operation in {"init", "generate", "evaluate", "merge"}
        with journal_lock(args.artifact) if mutating else nullcontext():
            if args.operation == "init":
                if args.artifact.exists():
                    raise ValueError("Artifact already exists.")
                model = load_yaml(MODEL, ModelConfig)
                _, sha = load_tasks(PILOT)
                if args.provider == "bedrock" and args.model_version == "fixture-v2":
                    raise ValueError(
                        "Record the Bedrock model revision or deployment identifier."
                    )
                state = Journal(
                    plan=Plan(
                        provider=args.provider,
                        model=model.model_id
                        if args.provider == "bedrock"
                        else "mock-fixtures-v2",
                        model_version=args.model_version,
                        benchmark_sha256=sha,
                        commit=revision(),
                        count=args.count,
                        input_bound=args.input_bound,
                        config=InferenceConfig(
                            temperature=model.temperature,
                            max_output_tokens=model.max_output_tokens,
                        ),
                        model_config_sha256=digest(MODEL.read_bytes()),
                    )
                )
                save(args.artifact, state)
            else:
                state = load(args.artifact)
            if args.operation in {"init", "estimate"}:
                amount = (
                    estimate(state.plan, load_yaml(MODEL, ModelConfig))
                    if state.plan.provider == "bedrock"
                    else Decimal(0)
                )
                print(
                    json.dumps(
                        {
                            "experiment": state.plan.id,
                            "estimated_upper_usd": str(amount),
                            "cap_usd": str(CAPS[state.plan.count]),
                        }
                    )
                )
            elif args.operation == "generate":
                generate(
                    args.artifact,
                    state,
                    confirmation=args.confirm,
                    region_verified=args.region_verified,
                )
            elif args.operation == "evaluate":
                evaluate(state, ContainerExecutionBackend(args.image))
                save(args.artifact, state)
            elif args.operation == "split":
                split_for_dispatch(state, args.report_dir)
            elif args.operation == "merge":
                if not args.results:
                    raise ValueError("Supply returned journals using --results.")
                merge_results(state, [load(path) for path in args.results])
                save(args.artifact, state)
            else:
                write_reports(args.report_dir, comparison(state))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        # Avoid printing Pydantic input values or upstream response contents.
        if type(exc) is ValueError:
            print(str(exc), file=sys.stderr)
        else:
            print("Evaluation operation failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
