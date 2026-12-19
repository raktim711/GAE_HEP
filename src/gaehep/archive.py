"""Restore the model checkpoints and per-run figures that were moved out of the working tree.

They remain in git history at ``ARCHIVE_SHA``; ``gaehep restore-archive`` (``make restore-archive``) checks them
out again as untracked, git-ignored files, so ``git status`` stays clean.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ARCHIVE_SHA = "86bb8a2d7a720049e9848691679cad234992f9f7"

PATHSPECS = {
    "models": [":(glob)results/models/*/model.pt"],
    "figures": [":(glob)results/runs/*/figures/*.png"],
}
PATHSPECS["all"] = PATHSPECS["models"] + PATHSPECS["figures"]


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError("restore-archive: git is not installed or not on PATH") from None
    except subprocess.CalledProcessError as err:
        raise RuntimeError(
            f"restore-archive: `git {' '.join(args)}` failed ({err.returncode}): {(err.stderr or '').strip()}"
        ) from err


def repo_root(repo: str | Path | None = None) -> Path:
    cwd = Path(repo) if repo is not None else Path(__file__).resolve().parent
    out = _git(cwd, "rev-parse", "--show-toplevel").stdout.strip()
    return Path(out)


def _restore(root: Path, sha: str, what: str) -> int:
    if what not in PATHSPECS:
        raise ValueError(f"what must be one of {sorted(PATHSPECS)}, got {what!r}")
    specs = PATHSPECS[what]
    if _git(root, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0:
        _git(root, "fetch", "--depth", "1", "origin", sha)  # needs network access to the remote
    _git(root, "checkout", sha, "--", *specs)  # fails if the commit has no matching file
    names = [n for n in _git(root, "diff", "--cached", "--name-only", "--", *specs).stdout.split("\n") if n]
    _git(root, "reset", "-q", "--", *specs)  # unstage: the files stay on disk as untracked, git-ignored files
    return len(names)


def restore_archive(what: str = "all", repo: str | Path | None = None) -> int:
    """Check the archived files out of ``ARCHIVE_SHA`` and unstage them; returns the number of files restored."""
    return _restore(repo_root(repo), ARCHIVE_SHA, what)
