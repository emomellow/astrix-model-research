# Astrix Model Research

Astrix Model Research is an offline-first research platform for measuring code generation, static verification and bounded repair. Qwen3-Coder-Next on Amazon Bedrock is the intended model baseline. The current pilot uses scripted fixtures and makes no model performance claims.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,aws]'
astrix-research doctor
astrix-research config validate
astrix-research benchmark list
astrix-research benchmark run --provider mock --output artifacts/pilot.json
astrix-research benchmark report artifacts/pilot.json
astrix-research benchmark estimate --input-tokens 1000 --output-tokens 4096
astrix-research budget status
```

Run these commands from the checkout root. Output commands require a new filename. The optional `analysis` extra enables Parquet export. The model adapter uses the optional `aws` extra. The default package has no training dependencies.

- [Architecture](docs/architecture.md)
- [Development and CI](docs/development.md)
- [Google Colab](docs/colab.md)
- [AWS, pricing and budget](docs/aws.md)
- [Benchmark methodology](docs/benchmarking.md)
- [Dataset workflow](datasets/README.md)
- [Security](docs/security.md)
- [Training plan](docs/training.md) and [roadmap](docs/roadmap.md)

Astrix AI participates in NVIDIA Inception and has AWS Activate credit. Program participation and credits describe support and funding only.

The pilot now contains 30 tasks. Static analysis is the default. See [sandbox execution](docs/sandbox.md) for the optional functional run and its isolation requirements.

See [paired model evaluation](docs/live-evaluation.md) for the offline Phase 3 workflow.
