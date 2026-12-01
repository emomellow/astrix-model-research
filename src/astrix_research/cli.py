import argparse
import json
import platform
import sys
from pathlib import Path

from pydantic import ValidationError

from .aws import quote
from .benchmark import (
    BenchmarkConfig,
    BenchmarkRun,
    load_tasks,
    run_benchmark,
    summarize,
)
from .budget import BudgetLedger
from .config import ModelConfig, Settings, load_yaml
from .datasets import export_records, load_records
from .execution import ContainerExecutionBackend

MODEL_CONFIG = Path("configs/models/qwen3-coder-next.yaml")
SETTINGS = Path("configs/default.yaml")
BENCHMARK_CONFIG = Path("configs/benchmarks/baseline.yaml")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="astrix-research")
    actions = root.add_subparsers(dest="area", required=True)
    actions.add_parser("doctor")
    config = actions.add_parser("config").add_subparsers(dest="action", required=True)
    config.add_parser("validate")
    benchmark = actions.add_parser("benchmark").add_subparsers(
        dest="action", required=True
    )
    benchmark.add_parser("list")
    run = benchmark.add_parser("run")
    run.add_argument("--provider", choices=["mock"], default="mock")
    run.add_argument("--output", type=Path)
    run.add_argument(
        "--sandbox-image", help="Immutable ID of a trusted local Python image"
    )
    estimate = benchmark.add_parser("estimate")
    estimate.add_argument("--input-tokens", type=int, required=True)
    estimate.add_argument("--output-tokens", type=int, required=True)
    report = benchmark.add_parser("report")
    report.add_argument("report", type=Path)
    dataset = actions.add_parser("dataset").add_subparsers(dest="action", required=True)
    for name in ("validate", "export"):
        command = dataset.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("--training", action="store_true")
        if name == "export":
            command.add_argument("output", type=Path)
            command.add_argument("--min-quality", type=float, default=0)
            command.add_argument("--split", choices=["train", "validation", "test"])
    budget = actions.add_parser("budget").add_subparsers(dest="action", required=True)
    budget.add_parser("status")
    return root


def execute(args: argparse.Namespace) -> object:
    if args.area == "doctor":
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "default_provider": "mock",
            "live_cli": False,
        }
    if args.area == "budget":
        settings = load_yaml(SETTINGS, Settings)
        return BudgetLedger(Path("artifacts/budget.sqlite"), settings.budget).status()
    if args.area == "config":
        load_yaml(SETTINGS, Settings)
        model = load_yaml(MODEL_CONFIG, ModelConfig)
        manifest = load_yaml(BENCHMARK_CONFIG, BenchmarkConfig)
        load_tasks(Path(manifest.tasks))
        return {
            "valid": True,
            "region": model.region,
            "pricing_available": model.region in model.prices,
        }
    if args.area == "benchmark" and args.action == "estimate":
        model = load_yaml(MODEL_CONFIG, ModelConfig)
        return {
            "estimate": quote(model, args.input_tokens, args.output_tokens).model_dump(
                mode="json"
            ),
            "price": model.prices[model.region].model_dump(mode="json"),
            "dry_run": True,
        }
    if args.area == "benchmark" and args.action == "report":
        return summarize(BenchmarkRun.model_validate_json(args.report.read_bytes()))
    path = Path(load_yaml(BENCHMARK_CONFIG, BenchmarkConfig).tasks)
    if args.area == "benchmark" and args.action == "run":
        backend = (
            ContainerExecutionBackend(args.sandbox_image)
            if args.sandbox_image
            else None
        )
        result = run_benchmark(
            path, load_yaml(SETTINGS, Settings).repair_iterations, backend
        )
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(result.model_dump_json(indent=2) + "\n")
        return summarize(result)
    tasks, _ = load_tasks(path)
    if args.area == "benchmark":
        return [task.model_dump(exclude={"fixtures", "cases"}) for task in tasks]
    records = load_records(
        args.source,
        {task.id for task in tasks},
        {f"{task.description} {task.input} {task.expected_behavior}" for task in tasks},
        training=args.training,
    )
    if args.action == "export":
        if not 0 <= args.min_quality <= 1:
            raise ValueError("Minimum quality must be between 0 and 1.")
        records = [
            item
            for item in records
            if item.quality_score >= args.min_quality
            and (args.split is None or item.split() == args.split)
        ]
        export_records(records, args.output)
    return {"records": len(records)}


def main() -> int:
    args = parser().parse_args()
    try:
        print(json.dumps(execute(args), indent=2, default=str))
    except ValidationError as exc:
        print(f"Validation failed in {exc.error_count()} field(s).", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
