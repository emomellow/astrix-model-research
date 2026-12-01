# Paired model evaluation

Run commands from the repository root. Install the package with `python -m pip install -e '.[dev,aws]'`. A comparison shares its initial response between Vanilla and Enhanced. Only Enhanced can receive feedback, with up to three repairs, one request at a time and retries disabled. The initial and final held-out scores are calculated independently of the diagnostic cases. The last case per task is held out from repair feedback. The source cases are repository-visible and should be supplemented by a separately controlled suite for blind model comparisons.

## Offline smoke, pilot and full plans

Use `astrix-evaluate init artifacts/run.jsonl --count 1`, `--count 5` or `--count 30`. The default provider uses repository-owned scripted reference candidates. Run `astrix-evaluate generate artifacts/run.jsonl`. Transfer the journal to a checkout at the same commit with a trusted Docker image and run `astrix-evaluate evaluate artifacts/run.jsonl --image "$image_id"`. Return the evaluated journal and repeat generation and evaluation until the report is complete. Each generation pass produces at most one candidate per task. A persisted interrupted request is terminal and never automatically resubmitted. Keep one operator per experiment and avoid concurrent copies. Use `astrix-evaluate report artifacts/run.jsonl --report-dir artifacts/comparison` for JSON, CSV and Markdown.

## GitHub Actions handoff

The feature branch runs the five-task and full thirty-task offline Docker benchmarks. For an authorized manual handoff:

1. In Colab, run `astrix-evaluate split artifacts/run.jsonl --report-dir artifacts/upload-round-1`. Each batch contains whole task histories, gzip-compressed and base64-encoded. No batch exceeds 60,000 characters.
2. Once the workflow is available on the default branch, open **Actions → Paired sandbox evaluation → Run workflow**. Select a branch or tag pointing to the journal's exact source commit. Paste one batch into `journal_base64` per run.
3. Download each run's `paired-evaluation` artifact. Extract the returned `journal.jsonl` into separate directories. Run `astrix-evaluate merge artifacts/run.jsonl --results artifacts/returned/*/journal.jsonl`. Merge verifies experiment identity and rejects changes to previously recorded inference or completed verification.
4. Run `astrix-evaluate report artifacts/run.jsonl`. If the report is still in progress, inspect any failures, generate the next repair round with the same approval and budget ledger, then repeat with a fresh batch directory.

Dispatch inputs can be visible in workflow metadata. Use them only for shareable candidates. For sensitive or unusually large candidates, transfer the journal to an authorized isolated worker at the same commit and invoke `astrix-evaluate evaluate` there. The GitHub job uses no AWS credentials and grants only repository read access.

The JSONL has a versioned header, candidate and result rows, and a SHA-256 footer. The evaluator checks the source commit and benchmark digest before processing. The checksum detects corruption, and authenticated transfer and a trusted evaluator are required to establish provenance. Heuristic credential scanning is supplemental. Review candidates before transfer and never upload tokens or private source. Keep held-out result artifacts separate from model prompts. Only allowlisted diagnostic codes and counts enter repair prompts.

## Future authorized Bedrock use

1. Verify AWS account status, model access in London, deployment identifier, and official prices. Update the model YAML with verified prices and date. Review the configured temperature and output limit against the deployment.
2. Enable live inference explicitly in model and budget YAML. Make the verified configuration available consistently in the inference and evaluation checkouts without committing credentials.
3. Use `astrix-evaluate init artifacts/run.jsonl --provider bedrock --model-version DEPLOYMENT --count 1`. Choose a conservative `--input-bound`. Use `astrix-evaluate estimate artifacts/run.jsonl` to review the total worst-case estimate across initial and repair generations. The smoke, pilot and full caps are USD 0.10, 1 and 5 respectively. The existing ledger also applies per-request and USD 50 total checks. Check the ledger and actual AWS billing separately.
4. After explicit approval, load the runtime secret through the approved secret store. In Colab use `AWS_BEARER_TOKEN_BEDROCK`. Run `astrix-evaluate generate artifacts/run.jsonl --region-verified --confirm EXPERIMENT_ID`. Keep the same persistent budget ledger across sessions. Remove the runtime secret when finished.
5. Transfer each candidate batch and return its evaluation journal before requesting another repair. Account-verification errors are recorded without retry. Review partial failures before authorizing a new experiment.

No model weights change. Mock results validate the harness. Vanilla measures initial responses, whereas Enhanced measures the system after bounded repairs. Absolute improvement is a fraction of paired tasks and relative improvement is null when the paired Vanilla baseline is zero. Metrics exclude unavailable infrastructure outcomes and report missing observations as null. The reports attribute initial tokens and cost to both modes for comparison, while the actual experiment requests that response only once.


## User-reported first Bedrock smoke request

The project operator reports a successful Converse call to `qwen.qwen3-coder-next` in `eu-west-2`. The call returned a Python primality-check function in 3.15 seconds, used 28 input and 512 output tokens, and ended with `max_tokens`. The reported estimated cost was USD 0.00097416. This is a connectivity observation. Independent correctness, account-wide access, and comparative performance were not measured in that request. A `max_tokens` response may be incomplete and still needs normal verification. Regional prices require separate verification before a live evaluation.

See [Enhanced verification v0.2](enhanced-verification-v2.md) for the optional versioned protocol.
