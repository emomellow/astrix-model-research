# Sandbox execution

The default benchmark is static. Functional execution is explicitly opt-in with a locally available, trusted Python image identified by immutable image ID.

```sh
# Provision an approved Python image separately. The benchmark never pulls it.
image_id=$(docker image inspect --format '{{.Id}}' python:3.13-slim)
astrix-research benchmark run --provider mock --sandbox-image "$image_id" \
  --output artifacts/pilot-functional.json
ASTRIX_TEST_SANDBOX_IMAGE="$image_id" pytest -q tests/test_sandbox_integration.py
```

The backend requires a local Linux Docker daemon with seccomp and CPU, memory, swap and process-limit support. It rejects images that declare volumes. Use a trusted image with Python at `/usr/local/bin/python`. Use the pinned image ID from the report to reproduce a run on the same platform. Run the smoke test on the intended daemon before collecting metrics.

Each independent case starts a separate container as UID/GID 65534. Networking is disabled, capabilities are dropped, new privileges are restricted, the root filesystem is read-only and an 8 MiB scratch tmpfs is used for multi-file cases. The policy limits CPU quota, memory, swap, process count and open files. The host bounds the attached output stream and wall time and attempts forced cleanup after each case. There are no bind mounts, host credential variables or Docker socket mounts. The Docker client uses a fresh configuration to prevent inherited Docker proxy settings from being inserted into the candidate environment.

The container receives candidate source, the callable name, and a single input. The expected value stays in the evaluator. The evaluator compares JSON output on the host. Single-file responses can be raw Python or a fenced Python block. Multi-file responses are JSON maps of module identifiers to Python source. `solution` contains the tested callable. This tests behaviors through the entry point. It does not prove that a particular division of responsibilities was implemented.

Static checks reject a small set of imports and builtins as an additional policy. They cannot prove code safety. The container shares a kernel with the host and is not an absolute isolation boundary. Use a dedicated worker with no sensitive workloads for adversarial inputs and evaluate stronger isolation such as microVMs for production. A cleanup or daemon failure requires operator inspection. OOM and oversized output are classified as resource limits. Some program-level errors caused by a resource limit are indistinguishable from other functional errors.

If isolation is unavailable, no candidate runs. Colab uses the static path and does not use a host subprocess as an execution fallback. The mock execution backend scripts outcomes for tests and does not execute code or produce functional benchmark scores.

## Hosted integration gate

The backend requires Linux cgroup v2. It runs a trusted preflight before marking a daemon usable. Every container checks its own effective CPU quota, memory and swap ceilings, process ceiling, network namespace, user, mount flags, capabilities, seccomp and no-new-privileges before reading candidate source. An unavailable or mismatched policy produces `sandbox_unavailable`.

The `sandbox-integration` job runs once per push to `feat/functional-verification` on a GitHub-hosted Ubuntu 24.04 runner, including pushes to the draft pull request branch. It uses a pinned Python image, a read-only repository token with checkout credentials discarded and a ten-minute job timeout. The integration suite fails if isolation cannot be established. It observes CPU throttling, an OOM kill, thread creation capped by the process ceiling, no external route, forced timeout cleanup and output truncation as a resource-limit failure.

The suite runs the 30-task, 95-case reference pilot and a separate pagination repair scenario with two intentionally wrong candidates and one regression. JSON results, JUnit XML and the runner capability report are retained as artifacts for seven days. The fixture pilot measures the harness. It does not measure Qwen performance.

For a dedicated runner with a trusted, locally loaded image, use `ASTRIX_REQUIRE_DOCKER=1 ASTRIX_TEST_SANDBOX_IMAGE="$image_id" pytest -q tests/test_sandbox_integration.py`. Set `ASTRIX_SANDBOX_REPORT_DIR` to save JSON reports locally.
