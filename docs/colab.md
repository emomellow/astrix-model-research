# Google Colab

Use an authenticated GitHub session on a trusted machine to download the private checkout, then upload a source archive to your own Colab session. Exclude Git metadata, local configuration, credentials and unrelated user files. Extract to `/content/astrix-model-research` and open the desired notebook from that checkout. The notebook can install the local package into the running kernel when needed.

Run `01_environment` for diagnostics, `02_baseline` for a fixture baseline, `03_benchmark` to write a run report, `04_dataset` for synthetic JSONL validation and export, or `05_analysis` to summarize a run. These examples never require an AWS secret. Before the session expires, download approved output files from `artifacts/` or copy them to an authorized persistent location.

Future authorized Bedrock sessions can store `AWS_BEARER_TOKEN_BEDROCK` in Colab Secrets. Grant notebook access explicitly. Load the secret into the SDK environment in memory only after the AWS prerequisites in [AWS setup](aws.md) are met. Clear the binding when the session ends and keep it out of URLs, cell outputs, saved notebooks and archives.

Phase 2 reports support functional metrics when a compatible external development environment provides Docker isolation. The Colab notebooks use the static mock benchmark and report functional fields as unavailable. Do not enable a local-subprocess fallback.
