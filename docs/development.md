# Development

Use Python 3.12 or 3.13. From the checkout root, install `.[dev,aws,analysis]` in a virtual environment to exercise all optional data dependencies. CI runs Ruff, strict Mypy, pytest with coverage, and the package build.

```bash
ruff check src tests
ruff format --check src tests
mypy src tests
pytest --cov=astrix_research --cov-report=term-missing
python -m build
```

The pytest fixture blocks outbound socket operations in the test process. Use local fixtures and injected clients for integration tests. Preserve report and dataset schema versions when making compatible changes.
