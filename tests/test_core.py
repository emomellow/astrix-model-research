import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

import pytest

from astrix_research.aws import guarded_bedrock, quote
from astrix_research.benchmark import run_benchmark, summarize
from astrix_research.budget import BudgetExceeded, BudgetLedger
from astrix_research.cli import main
from astrix_research.config import BudgetConfig, ModelConfig, Settings, load_yaml
from astrix_research.datasets import DatasetRecord, export_records, load_records
from astrix_research.providers import (
    BedrockProvider,
    ErrorKind,
    InferenceConfig,
    Message,
    MockProvider,
    ModelRequest,
    ProviderError,
)
from astrix_research.repair import run_repair
from astrix_research.verification import PythonAstVerifier, VerificationRequest

MODEL = Path("configs/models/qwen3-coder-next.yaml")
PILOT = Path("benchmarks/tasks/pilot.json")


def request() -> ModelRequest:
    return ModelRequest(
        model_id="model",
        messages=[Message(role="user", content="prompt")],
        config=InferenceConfig(retries=2),
        system="system",
    )


def test_config_and_quote() -> None:
    model = load_yaml(MODEL, ModelConfig)
    assert not model.live_inference_enabled
    assert load_yaml(Path("configs/default.yaml"), Settings).repair_iterations == 3
    assert quote(model, 1_000_000, 1_000_000).amount == Decimal("2.64")
    with pytest.raises(ValueError):
        Settings(repair_iterations=6)


def test_budget(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite"
    ledger = BudgetLedger(
        path,
        BudgetConfig(
            live_inference_enabled=True,
            max_single_experiment_cost=Decimal(".15"),
            total_experiment_budget=Decimal(".20"),
        ),
    )
    with pytest.raises(BudgetExceeded, match="confirmation"):
        ledger.reserve("first", Decimal(".10"), confirmed=False)
    with pytest.raises(BudgetExceeded, match="allowed"):
        ledger.reserve("first", Decimal(".11"), confirmed=True)
    ledger.reserve("first", Decimal(".10"), confirmed=True)
    with pytest.raises(BudgetExceeded, match="Experiment"):
        ledger.reserve("first", Decimal(".06"), confirmed=True)
    ledger.reserve("second", Decimal(".10"), confirmed=True)
    with pytest.raises(BudgetExceeded, match="Total"):
        ledger.reserve("other", Decimal(".01"), confirmed=True)
    assert ledger.status()["reserved_total"] == Decimal(".20")


class FakeClient:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.error = error

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        assert kwargs["system"] == [{"text": "system"}]
        if self.error:
            raise self.error
        return {
            "output": {"message": {"content": [{"text": "x = 1"}]}},
            "usage": {"inputTokens": 10, "outputTokens": 3},
            "stopReason": "end_turn",
        }


class AccountPending(Exception):
    response: ClassVar[dict[str, dict[str, str]]] = {
        "Error": {
            "Code": "AccessDeniedException",
            "Message": "Your account is currently being verified.",
        }
    }


def test_bedrock_mock(tmp_path: Path) -> None:
    client = FakeClient()
    with pytest.raises(ProviderError) as disabled:
        BedrockProvider(lambda _: client).generate(request())
    assert disabled.value.kind == ErrorKind.DISABLED
    assert client.calls == 0
    result = BedrockProvider(lambda _: client, lambda _: None).generate(request())
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 3
    assert result.text == "x = 1"
    failed = FakeClient(AccountPending())
    with pytest.raises(ProviderError) as pending:
        BedrockProvider(lambda _: failed, lambda _: None).generate(request())
    assert pending.value.kind == ErrorKind.ACCOUNT_VERIFICATION
    assert failed.calls == 1
    with pytest.raises(ValueError, match="opt-ins"):
        guarded_bedrock(
            load_yaml(MODEL, ModelConfig),
            BudgetLedger(tmp_path / "budget.sqlite", BudgetConfig()),
            "x",
            lambda _: 10,
        )


def test_static_verification_and_repair() -> None:
    verifier = PythonAstVerifier()
    assert verifier.verify(VerificationRequest(source="raise RuntimeError()")).valid
    assert not verifier.verify(VerificationRequest(source="return 1")).valid
    provider = MockProvider({"prompt": ["def f(", "def f(", "x = 1"]})
    result = run_repair(provider, verifier, request())
    assert result.stop_reason == "repeated_diagnostic"
    assert len(result.iterations) == 2


def test_mock_benchmark() -> None:
    result = run_benchmark(PILOT, 3)
    report = summarize(result)
    assert report["tasks"] == 30
    assert report["repair_iterations"] == 1
    assert report["repair_success_rate"] == 1
    assert report["functional_correctness"] is None
    assert report["estimated_cost_usd"] == "0"


def test_dataset(tmp_path: Path) -> None:
    record = DatasetRecord(
        id="1",
        task_id="known",
        prompt="example",
        model_id="mock",
        quality_score=0.8,
        dataset_version="1",
        source="fixture",
        license="CC0",
        timestamp=datetime.now(UTC),
        rights_verified=True,
        consent_verified=True,
    )
    path = tmp_path / "dataset.jsonl"
    export_records([record], path)
    assert load_records(path, set(), set()) == [record]
    with pytest.raises(ValueError, match="Ineligible"):
        load_records(path, {"known"}, set(), training=True)
    path.write_text(record.model_dump_json() + "\n" + record.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_records(path, set(), set())
    path.write_text(
        record.model_copy(update={"prompt": "token = " + "a" * 28}).model_dump_json()
    )
    with pytest.raises(ValueError, match="secret"):
        load_records(path, set(), set())


def test_cli_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.json"
    monkeypatch.setattr(
        "sys.argv", ["astrix-research", "benchmark", "run", "--output", str(path)]
    )
    assert main() == 0
    actual = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(
        "sys.argv", ["astrix-research", "benchmark", "report", str(path)]
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out) == actual


def test_parquet(tmp_path: Path) -> None:
    parquet = pytest.importorskip("pyarrow.parquet")
    record = DatasetRecord(
        id="p1",
        task_id="synthetic",
        prompt="Synthetic prompt",
        model_id="mock",
        quality_score=0.9,
        dataset_version="1",
        source="fixture",
        license="CC0",
        timestamp=datetime.now(UTC),
    )
    path = tmp_path / "dataset.parquet"
    export_records([record], path)
    rows = parquet.read_table(path).to_pylist()
    assert rows[0]["split"] == record.split()
    assert DatasetRecord.model_validate_json(rows[0]["record_json"]) == record


def test_provider_retries_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class FlakyClient(FakeClient):
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            if not self.calls:
                self.calls += 1
                raise TimeoutError("details withheld")
            return super().converse(**kwargs)

    monkeypatch.setattr("astrix_research.providers.sleep", lambda _: None)
    client = FlakyClient()
    checks: list[str] = []
    response = BedrockProvider(
        lambda _: client, lambda req: checks.append(req.model_id)
    ).generate(request())
    assert response.stop_reason == "end_turn"
    assert client.calls == 2
    assert checks == ["model", "model"]


def test_guarded_bedrock_accounts_for_each_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    from datetime import date

    model = load_yaml(MODEL, ModelConfig)
    model.live_inference_enabled = True
    model.prices[model.region].recorded_on = date.today()
    model.prices[model.region].source = "https://aws.amazon.com/bedrock/pricing/"
    ledger = BudgetLedger(
        tmp_path / "usage.sqlite", BudgetConfig(live_inference_enabled=True)
    )

    class FakeRuntime(FakeClient):
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["modelId"] == model.model_id
            if not self.calls:
                self.calls += 1
                raise TimeoutError
            return super().converse(**kwargs)

    runtime = FakeRuntime()
    boto3 = importlib.import_module("boto3")
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kw: runtime)
    monkeypatch.setattr("astrix_research.providers.sleep", lambda _: None)
    provider = guarded_bedrock(
        model,
        ledger,
        "experiment",
        lambda _: 100,
        confirmed=True,
        region_access_verified=True,
    )
    model_request = request().model_copy(update={"model_id": model.model_id})
    usage = provider.generate(model_request).usage
    status = ledger.status()
    assert runtime.calls == 2
    assert (
        status["settled_actual"]
        == quote(model, usage.input_tokens, usage.output_tokens).amount
    )
    assert (
        status["unsettled_upper_bound"]
        == quote(model, 100, model_request.config.max_output_tokens).amount
    )


def test_legacy_budget_migration_preserves_settlement_after_vacuum(
    tmp_path: Path,
) -> None:
    import sqlite3
    from contextlib import closing
    from decimal import Decimal

    from astrix_research.budget import BudgetLedger
    from astrix_research.config import BudgetConfig

    path = tmp_path / "budget.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE reservations (experiment TEXT NOT NULL, day TEXT NOT NULL, usd TEXT NOT NULL);"
            "CREATE TABLE settlements (reservation_id INTEGER PRIMARY KEY, actual_usd TEXT NOT NULL);"
            "INSERT INTO reservations (rowid, experiment, day, usd) VALUES (8, 'prior', '2026-12-01', '0.7');"
            "INSERT INTO settlements VALUES (8, '0.2');"
        )
    ledger = BudgetLedger(path, BudgetConfig())
    assert ledger.status()["settled_actual"] == Decimal("0.2")
    with closing(sqlite3.connect(path)) as db:
        db.execute("VACUUM")
    assert ledger.status()["reserved_total"] == Decimal("0.2")
