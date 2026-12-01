# Google Colab

Use a checkout pinned to the exact source commit when you run evaluator tests or prepare a journal. The journal records the real `HEAD` commit, and the GitHub Actions sandbox checks that it is running the same commit.

## Set up the checkout

1. Open the commit page on GitHub and copy its full 40-character SHA. Pick a commit that contains these setup instructions and the evaluator you plan to run.
2. Open [00_colab_checkout.ipynb](../notebooks/00_colab_checkout.ipynb) in Colab. For a private origin, download just this notebook from GitHub and upload it to Colab if the **Open in Colab** picker cannot access it. Review the notebook before granting secret access.
3. For a private repository, create an expiring fine-grained GitHub personal access token restricted to this repository, with **Contents: Read-only** and the associated read-only metadata permission. An organization may need to approve the token first. Store it in Colab Secrets as `ASTRIX_GITHUB_READ_TOKEN` and enable access only for the setup notebook. Set `PRIVATE_REPOSITORY = True`. Public checkouts can leave it false.
4. Enter the SHA in `ASTRIX_COMMIT`, uncomment `prepare_repository()`, and run the setup cells. The bootstrap fetches only the requested commit, checks out a detached HEAD and checks the origin, commit and working tree before installing the local package. The token lives in the HTTPS fetch subprocess environment and is omitted from the origin URL, Git configuration on disk and notebook output. When setup finishes, revoke notebook access to the token if you no longer need another fetch.
5. Run `!cd /content/astrix-model-research && python -m pytest -q` in Colab. For Phase 3, open `06_live_evaluation.ipynb` and use the same commit in the sandbox. Before using **Run workflow** in GitHub, select a branch or tag at that exact commit. See the [paired evaluation guide](live-evaluation.md) for transfer instructions.

The setup reuses a clean checkout at the same SHA. To change SHA or keep an edited checkout, use a fresh Colab session or move the old checkout to a separate path first. The helper never resets an existing checkout. Before the session expires, save approved outputs from `artifacts/` to authorized storage.

## ZIP limitations

A GitHub ZIP can supply package source for static use. It lacks the Git object database, so commit-bound tests, evaluation journals and sandbox handoff require a verified checkout. Copying a SHA into the ZIP or initializing a new Git repository there cannot restore the original commit identity. Fetch the original commit with the bootstrap and move only the outputs you need.

## Evaluation and secrets

Run notebooks `01`–`05` for diagnostics, mock baseline, benchmark, synthetic dataset and report analysis. Colab does not run generated candidate Python. Functional evaluation runs in the Docker sandbox. The optional Bedrock secret `AWS_BEARER_TOKEN_BEDROCK` is separate from GitHub checkout and is used only after explicit live approval. See [AWS setup](aws.md).
