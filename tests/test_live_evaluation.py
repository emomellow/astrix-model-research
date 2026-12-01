import json
from pathlib import Path

import pytest

from astrix_research.execution import (
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    SandboxCapabilities,
)
from astrix_research.live_evaluation import (
    MODEL,
    PILOT,
    Journal,
    Plan,
    comparison,
    digest,
    evaluate,
    generate,
    load,
    revision,
    save,
    write_reports,
)
from astrix_research.providers import InferenceConfig


class ScriptedBackend:
    capabilities = SandboxCapabilities(backend="mock", available=True, isolated=False)

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        # Independent scripted observations. Candidate Python is never run on the host.
        value: int | str | None
        if request.entrypoint == "total":
            totals = {"[]": 0, "[2, -5, 3]": 0, "[-7]": -7}
            value = totals[json.dumps(request.args[0])]
        else:
            translations = {"  HéLLo ": "héllo", " \t": "", "a  B": "a  b"}
            value = translations.get(str(request.args[0]))
            if value is None:
                return ExecutionResult(status=ExecutionStatus.SUCCESS)
        return ExecutionResult(status=ExecutionStatus.SUCCESS, value=value)


def make_journal() -> Journal:
    return Journal(
        plan=Plan(
            model="mock-fixtures-v2",
            model_version="fixture-v2",
            count=5,
            commit=revision(),
            benchmark_sha256=digest(PILOT.read_bytes()),
            model_config_sha256=digest(MODEL.read_bytes()),
            input_bound=8192,
            config=InferenceConfig(),
        )
    )


def test_paired_resume_and_report(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    state = make_journal()
    save(path, state)
    generate(path, load(path))
    state = load(path)
    assert len(state.attempts) == 5
    generate(path, state)
    assert len(state.attempts) == 5
    evaluate(state, ScriptedBackend())
    save(path, state)
    generate(path, load(path))
    state = load(path)
    repair = next(
        item
        for item in state.attempts
        if item.task == "empty-total" and item.index == 1
    )
    assert repair.response is not None
    evaluate(state, ScriptedBackend())
    report = comparison(state)
    vanilla, enhanced = report["vanilla"], report["enhanced"]
    assert isinstance(vanilla, dict) and isinstance(enhanced, dict)
    assert vanilla["pass_at_1"] == enhanced["pass_at_1"] == 0.2
    assert vanilla["functional_correctness"] == 0.2
    assert enhanced["functional_correctness"] == 0.4
    assert report["relative_improvement"] == 1
    assert enhanced["repair_success_rate"] == 0.25
    write_reports(tmp_path, report)
    assert (tmp_path / "comparison.csv").is_file()
    assert "Provider **mock**" in (tmp_path / "comparison.md").read_text()


def test_tampering_and_unconfirmed_live(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    state = make_journal()
    save(path, state)
    path.write_bytes(path.read_bytes().replace(b"fixture-v2", b"fixture-v3"))
    with pytest.raises(ValueError, match="checksum"):
        load(path)
    state.plan.provider = "bedrock"
    with pytest.raises(ValueError, match="Confirm"):
        generate(path, state)
    assert not state.attempts


def test_dispatch_batch_round_trip(tmp_path: Path) -> None:
    import base64
    import gzip

    from astrix_research.live_evaluation import merge_results, split_for_dispatch

    state = make_journal()
    path = tmp_path / "run.jsonl"
    generate(path, state)
    batch_dir = tmp_path / "batches"
    split_for_dispatch(state, batch_dir)
    upload = next(batch_dir.glob("*.txt"))
    path.write_bytes(gzip.decompress(base64.b64decode(upload.read_text())))
    returned = load(path)
    evaluate(returned, ScriptedBackend())
    altered = returned.model_copy(deep=True)
    altered.attempts[0].cost = None
    with pytest.raises(ValueError, match="changes or duplicates"):
        merge_results(state, [altered])
    assert state.attempts[0].feedback is None
    merge_results(state, [returned])
    assert state.attempts[0].feedback is not None


def test_experiment_journal_rejects_parallel_writers(tmp_path: Path) -> None:
    from astrix_research.live_evaluation import journal_lock

    path = tmp_path / "run.jsonl"
    with (
        journal_lock(path),
        pytest.raises(ValueError, match="Another operation"),
        journal_lock(path),
    ):
        pytest.fail("A second writer acquired the same journal.")


def test_returned_success_requires_planned_cases(tmp_path: Path) -> None:
    from astrix_research.live_evaluation import merge_results
    from astrix_research.verification import VerificationResult

    state = make_journal()
    generate(tmp_path / "run.jsonl", state)
    returned = state.model_copy(deep=True)
    returned.attempts[0].held_out = VerificationResult(
        valid=True,
        diagnostics=[],
        status=ExecutionStatus.SUCCESS,
        isolated_execution=True,
    )
    with pytest.raises(ValueError, match="planned cases"):
        merge_results(state, [returned])
    assert state.attempts[0].held_out is None
