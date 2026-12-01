from pathlib import Path

import pytest

from astrix_research.execution import (
    ExecutionResult,
    ExecutionStatus,
    SandboxCapabilities,
)
from astrix_research.live_evaluation import (
    MODEL,
    PILOT,
    Attempt,
    Journal,
    Plan,
    comparison,
    digest,
    evaluate,
    generate,
    load,
    merge_results,
    pending,
    request_for,
    revision,
    save,
    tasks_for,
    termination,
)
from astrix_research.output_protocol import extract, interface_issue
from astrix_research.providers import InferenceConfig, ModelResponse, TokenUsage
from astrix_research.verification import VerificationResult

FENCED_TOTAL = "Here is the implementation.\n```python\ndef total(items): return sum(items)\n```\nAn explanation."
NESTED_CLOCK = "def create_clock_service(clock):\n    def read_clock(ticks): return []\n    return read_clock"


@pytest.mark.parametrize(
    "raw",
    [
        "```python\nx = 1\n```\n```python\nx = 2\n```",
        "```python\nx = 1",
        "```python\nx = 1\n```\n~~~python\nx = 2\n~~~",
        "```sh\necho hello\n```",
    ],
)
def test_ambiguous_and_unsupported_fences_fail_closed(raw: str) -> None:
    assert extract(raw, multi_file=False).strategy == "rejected"


def test_parser_recovers_prose_and_preserves_raw_python_and_bundle() -> None:
    parsed = extract(FENCED_TOTAL, multi_file=False)
    assert parsed.strategy == "markdown"
    assert parsed.source == "def total(items): return sum(items)"
    raw = 'value = """\n```python\ntext\n```\n"""'
    assert extract(raw, multi_file=False).source == raw
    bundle = '{"solution":"from helper import total","helper":"def total(items): return sum(items)"}'
    assert extract(f"```json\n{bundle}\n```", multi_file=True).source == bundle
    assert (
        extract('{"solution":"x","solution":"y"}', multi_file=True).strategy
        == "rejected"
    )


@pytest.mark.parametrize(
    ("source", "code"),
    [
        (NESTED_CLOCK, "nested_entrypoint"),
        ("def another(ticks): return []", "wrong_entrypoint_name"),
        ("def read_clock(ticks, *, missing): return []", "signature_mismatch"),
        ("async def read_clock(ticks): return []", "untestable_entrypoint"),
        ("value = 1", "missing_entrypoint"),
    ],
)
def test_contract_diagnostics(source: str, code: str) -> None:
    issue = interface_issue(
        source, "read_clock", {1}, multi_file=False, required_modules=set()
    )
    assert issue is not None and issue.code == code


def test_required_modules_and_positional_signatures() -> None:
    source = '{"solution":"def total(items, /, extra=0): return 0","other":"x = 0"}'
    issue = interface_issue(
        source, "total", {1}, multi_file=True, required_modules={"helper"}
    )
    assert issue is not None and issue.code == "missing_module"
    assert (
        interface_issue(
            source, "total", {1, 2}, multi_file=True, required_modules={"other"}
        )
        is None
    )


class SandboxFixture:
    capabilities = SandboxCapabilities(backend="mock", available=True, isolated=False)

    def execute(self, request: object) -> ExecutionResult:
        from astrix_research.execution import ExecutionRequest

        assert isinstance(request, ExecutionRequest)
        if request.entrypoint == "read_clock":
            return ExecutionResult(status=ExecutionStatus.FUNCTIONAL_ERROR)
        assert request.entrypoint == "total"
        return ExecutionResult(
            status=ExecutionStatus.SUCCESS, value=0 if request.args != [[-7]] else -7
        )


def test_v2_same_initial_parser_gain_and_artifact_round_trip(tmp_path: Path) -> None:
    journal = Journal(
        schema_version=2,
        plan=Plan(
            model="mock-fixtures-v2",
            model_version="fixture-v2",
            count=5,
            commit=revision(),
            benchmark_sha256=digest(PILOT.read_bytes()),
            model_config_sha256=digest(MODEL.read_bytes()),
            input_bound=8192,
            config=InferenceConfig(),
            prompt_version=2,
            verification_protocol=2,
        ),
    )
    attempt = Attempt(
        task="empty-total",
        index=0,
        response=ModelResponse(
            text=FENCED_TOTAL,
            usage=TokenUsage(input_tokens=0, output_tokens=0),
            latency_seconds=0,
            stop_reason="fixture",
        ),
    )
    journal.attempts.append(attempt)
    returned = journal.model_copy(deep=True)
    evaluate(returned, SandboxFixture())
    merge_results(journal, [returned])
    attempt = journal.attempts[0]
    assert attempt.feedback and attempt.feedback.valid
    assert attempt.raw_vanilla and not attempt.raw_vanilla.valid
    assert attempt.normalized_vanilla and attempt.normalized_vanilla.valid
    assert not pending([attempt], 3, 2)
    path = tmp_path / "v2.jsonl"
    save(path, journal)
    restored = load(path)
    assert restored == journal
    report = comparison(restored)
    assert report["parser_gain"] == 1
    assert report["repair_gain"] == 0
    assert report["actual_experiment_cost_usd"] is None
    assert report["avoided_api_requests"] is None
    restored.schema_version = 1
    with pytest.raises(ValueError, match="protocol"):
        tasks_for(restored)


def test_adaptive_repair_changes_strategy_without_exposing_held_out(
    tmp_path: Path,
) -> None:
    journal = Journal(
        schema_version=2,
        plan=Plan(
            model="mock-fixtures-v2",
            model_version="fixture-v2",
            count=5,
            commit=revision(),
            benchmark_sha256=digest(PILOT.read_bytes()),
            model_config_sha256=digest(MODEL.read_bytes()),
            input_bound=8192,
            config=InferenceConfig(),
            prompt_version=2,
            verification_protocol=2,
        ),
    )
    task = next(task for task in tasks_for(journal) if task.id == "inject-clock")
    response = ModelResponse(
        text=NESTED_CLOCK,
        usage=TokenUsage(input_tokens=0, output_tokens=0),
        latency_seconds=0,
        stop_reason="fixture",
    )
    initial = Attempt(task=task.id, index=0, response=response)
    journal.attempts.append(initial)
    evaluate(journal, SandboxFixture())
    assert (
        initial.feedback and initial.feedback.diagnostics[0].code == "nested_entrypoint"
    )
    assert pending([initial], 3, 2)
    assert (
        "nested_entrypoint"
        in request_for(journal.plan, task, initial).messages[-1].content
    )
    assert "case-" not in request_for(journal.plan, task, initial).messages[-1].content
    history = [
        initial,
        initial.model_copy(update={"index": 1, "strategy": "diagnostic"}),
    ]
    assert not pending(history, 3, 1)
    assert pending(history, 3, 2)
    assert (
        "Recheck the exact"
        in request_for(journal.plan, task, history[-1]).messages[-1].content
    )
    history.append(initial.model_copy(update={"index": 2, "strategy": "contract"}))
    assert (
        "different approach"
        in request_for(journal.plan, task, history[-1]).messages[-1].content
    )
    history.append(initial.model_copy(update={"index": 3, "strategy": "regenerate"}))
    assert not pending(history, 3, 2)
    assert termination(history, journal.plan) == "repeated_candidate"
    # A lost response is terminal for its attempt, even for the new protocol.
    unknown = Attempt(task=task.id, index=0, error="interrupted")
    assert not pending([unknown], 3, 2)
    assert termination([unknown], journal.plan) == "interrupted"
    # The existing guard still refuses Bedrock before creating an attempt.
    journal.plan.provider = "bedrock"
    journal.attempts.clear()
    with pytest.raises(ValueError, match="Confirm"):
        generate(tmp_path / "run.jsonl", journal)
    assert not journal.attempts


def test_infrastructure_does_not_trigger_repair() -> None:
    feedback = VerificationResult(
        valid=False, diagnostics=[], status=ExecutionStatus.SANDBOX_UNAVAILABLE
    )
    assert not pending([Attempt(task="empty-total", index=0, feedback=feedback)], 3, 2)
