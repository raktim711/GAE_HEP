"""restore_archive: files committed in an archive commit and deleted later come back untracked and unstaged."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from gaehep.archive import _restore, restore_archive
from gaehep.config import require_weights


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / ".gitignore").write_text("results/models/*/model.pt\nresults/runs/*/figures/*.png\n")
    files = {"results/models/a/model.pt": b"weights", "results/runs/r/figures/x.png": b"png"}
    for rel, data in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    (tmp_path / "results/runs/r/metrics.json").write_text("{}")
    _git(tmp_path, "add", "-f", ".")
    _git(tmp_path, "commit", "-qm", "archive")
    sha = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "rm", "-q", "results/models/a/model.pt", "results/runs/r/figures/x.png")
    _git(tmp_path, "commit", "-qm", "slim")
    return tmp_path, sha


@pytest.mark.parametrize(("what", "n"), [("all", 2), ("models", 1), ("figures", 1)])
def test_restore_brings_files_back_untracked(repo, what, n):
    root, sha = repo
    assert not (root / "results/models/a/model.pt").exists()
    assert _restore(root, sha, what) == n
    assert (root / "results/models/a/model.pt").exists() == (what != "figures")
    assert (root / "results/runs/r/figures/x.png").exists() == (what != "models")
    assert _git(root, "status", "--porcelain") == ""  # nothing staged, restored files are ignored
    assert _git(root, "diff", "--cached", "--name-only") == ""


def test_restore_bad_arguments(repo):
    root, sha = repo
    with pytest.raises(ValueError):
        _restore(root, sha, "nonsense")
    with pytest.raises(RuntimeError, match="restore-archive"):
        _restore(root, "0" * 40, "all")  # unknown commit; the fetch from a missing remote fails


def test_public_function_uses_repo_argument(repo, monkeypatch):
    root, sha = repo
    monkeypatch.setattr("gaehep.archive.ARCHIVE_SHA", sha)
    assert restore_archive("all", repo=root) == 2


def test_require_weights_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="make restore-archive"):
        require_weights(tmp_path / "model.pt")
    (tmp_path / "model.pt").write_bytes(b"x")
    assert require_weights(tmp_path / "model.pt") == tmp_path / "model.pt"
