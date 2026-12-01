import base64
import json
import subprocess
from pathlib import Path

import pytest

from astrix_research import colab_checkout
from astrix_research.live_evaluation import revision


def test_checkout_fetches_exact_commit_and_preserves_local_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = tmp_path / "remote"
    remote.mkdir()
    git = colab_checkout.git
    git(remote, "init")
    (remote / "file.txt").write_text("original")
    git(remote, "add", "file.txt")
    git(
        remote,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "initial",
    )
    commit = git(remote, "rev-parse", "HEAD")

    def offline_git(directory: Path, *args: str, token: str | None = None) -> str:
        if args[0] == "fetch":
            return git(directory, *args[:3], remote.as_uri(), args[-1])
        return git(directory, *args, token=token)

    monkeypatch.setattr(colab_checkout, "git", offline_git)
    destination = tmp_path / "checkout"
    assert colab_checkout.checkout(destination, commit) == destination
    assert colab_checkout.checkout(destination, commit) == destination
    monkeypatch.chdir(destination)
    assert revision() == commit
    assert git(destination, "remote", "get-url", "origin") == colab_checkout.REPOSITORY
    (destination / "file.txt").write_text("local changes")
    with pytest.raises(RuntimeError, match="has changes"):
        colab_checkout.checkout(destination, commit)
    assert (destination / "file.txt").read_text() == "local changes"


def test_git_auth_is_scoped_to_https_and_not_in_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "offline-test-value"
    monkeypatch.setenv("GIT_TRACE_CURL", "1")

    def run(
        command: list[str], *, env: dict[str, str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert not any(token in part for part in command)
        assert "http.followRedirects=false" in command
        assert "GIT_TRACE_CURL" not in env
        assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraHeader"
        assert (
            env["GIT_CONFIG_VALUE_0"]
            == "Authorization: Basic "
            + base64.b64encode(f"x-access-token:{token}".encode()).decode()
        )
        return subprocess.CompletedProcess(command, 1, "", token)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError) as failed:
        colab_checkout.git(tmp_path, "fetch", token=token)
    assert token not in str(failed.value)


def test_zip_reports_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"GitHub ZIP.*docs/colab.md"):
        revision()


def test_notebook_bootstrap_matches_tested_helper() -> None:
    notebook = json.loads(Path("notebooks/00_colab_checkout.ipynb").read_text())
    assert (
        "".join(notebook["cells"][1]["source"])
        == Path("src/astrix_research/colab_checkout.py").read_text()
    )
