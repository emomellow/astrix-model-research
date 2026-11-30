# Benchmark methodology

The pilot contains six original fixtures covering generation, bug fixing, algorithmic reasoning, architecture, defensive coding and a cross-module import boundary. The multi-file fixture verifies syntax of the consumer only. The eventual target is 100 independently reviewed tasks distributed 20/20/20/10/10/20 across those categories.

Each run records a UUID, a UTC timestamp, test corpus SHA-256, task versions, repair limit and per-attempt diagnostics and usage. Mock token and latency values are fixture values. Final syntax validity and repair statistics describe this fixture run. Pass@1, functional correctness, test pass rate and regression rate are null until independent functional evaluation is available. Task completion describes the completed report.

Expected behaviors are task specifications. Functional evaluation requires independently authored tests in an isolated executor with controlled system, file and network access. Generated code is parsed and compiled without execution. Model-generated tests alone cannot establish correctness.
