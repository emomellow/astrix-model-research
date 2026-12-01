"""Notebook bootstrap. Uses only Python's standard library and system Git."""

import base64
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REPOSITORY = "https://github.com/emomellow/astrix-model-research.git"


def git(directory: Path, *args: str, token: str | None = None) -> str:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GIT_", "GCM_"))
    }
    environment.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_ASKPASS="/bin/false",
    )
    if token:
        header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        environment.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="http.https://github.com/.extraHeader",
            GIT_CONFIG_VALUE_0=f"Authorization: Basic {header}",
        )
    result = subprocess.run(
        [
            "git",
            "-c",
            "http.followRedirects=false",
            "-c",
            "credential.helper=",
            "-C",
            str(directory),
            *args,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if result.returncode:
        # Git errors can contain server-controlled text. Never surface the auth process output.
        raise RuntimeError(
            f"Git {args[0]} failed (exit {result.returncode}). Check the commit and repository read access."
        )
    return result.stdout.strip()


def verify_checkout(destination: Path, commit: str) -> None:
    if git(destination, "rev-parse", "--show-toplevel") != str(destination.resolve()):
        raise RuntimeError("Expected a standalone Astrix Git checkout.")
    if git(destination, "remote", "get-url", "origin") != REPOSITORY:
        raise RuntimeError("Checkout origin does not match the Astrix repository.")
    if git(destination, "rev-parse", "--verify", "HEAD^{commit}") != commit:
        raise RuntimeError("Checkout does not match the requested commit.")
    if git(destination, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError(
            "Checkout has changes. Use a new destination for a clean setup."
        )


def checkout(destination: Path, commit: str, token: str | None = None) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Copy the full 40-character commit SHA from GitHub.")
    if destination.exists() or destination.is_symlink():
        verify_checkout(destination, commit)
        return destination
    with TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder) / "checkout"
        staging.mkdir()
        git(staging, "init")
        git(staging, "remote", "add", "origin", REPOSITORY)
        git(staging, "fetch", "--no-tags", "--depth=1", "origin", commit, token=token)
        if git(staging, "rev-parse", "--verify", "FETCH_HEAD^{commit}") != commit:
            raise RuntimeError("GitHub returned an unexpected commit.")
        git(staging, "checkout", "--detach", commit)
        verify_checkout(staging, commit)
        staging.rename(destination)
    return destination
