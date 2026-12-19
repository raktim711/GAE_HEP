"""Paths, YAML configs and small run-time helpers shared by all modules.

Data live outside the repository (default ``/home/claude/data/lhco``); override with ``GAEHEP_DATA``.
Results (metrics JSON, figures, small model files) live in ``<repo>/results`` unless ``GAEHEP_RESULTS`` is set.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Signal region used throughout the LHC Olympics literature (TeV -> GeV).
SR_MJJ = (3300.0, 3700.0)

# Sample identifiers used in processed files and split tables.
# bb1-bb3: the LHC Olympics 2020 black boxes (test only; bb1 can also be the training sample of E3)
SAMPLES = (
    "rnd",
    "qqq",
    "bb1",
    "bb2",
    "bb3",
)  # rnd: QCD background + 2-prong W' signal; qqq: 3-prong W' signal only
BLACKBOX_SAMPLES = ("bb1", "bb2", "bb3")

# m_jj windows (GeV) of the black-box signals: 400 GeV around the resonance mass, aligned with the 100 GeV
# bins of the bump hunt (docs/STUDY_PROTOCOL.md, section 5).  BB2 is background only; its null test searches
# the R&D signal region and the two black-box windows.
BLACKBOX_WINDOWS: dict[str, tuple[float, float]] = {"bb1": (3600.0, 4000.0), "bb3": (4000.0, 4400.0)}
BB2_WINDOWS: tuple[tuple[float, float], ...] = ((3300.0, 3700.0), (3600.0, 4000.0), (4000.0, 4400.0))


def data_dir() -> Path:
    return Path(os.environ.get("GAEHEP_DATA", "/home/claude/data/lhco"))


def raw_dir() -> Path:
    return data_dir() / "raw"


def processed_dir() -> Path:
    return data_dir() / "processed"


def results_dir() -> Path:
    return Path(os.environ.get("GAEHEP_RESULTS", REPO_ROOT / "results"))


RESTORE_HINT = "run `make restore-archive` (or `gaehep restore-archive`) to fetch the committed checkpoints"


def require_weights(path: str | Path) -> Path:
    """``path`` if the checkpoint exists, else FileNotFoundError with a hint on restoring the archived ones."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}; {RESTORE_HINT}")
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=_json_default)
    tmp.replace(path)


def load_json(path: str | Path) -> Any:
    with open(path) as fh:
        return json.load(fh)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (if importable)."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - also seed libraries that use the global RNG
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # pragma: no cover
        return "unknown"


def splits_sha256() -> str | None:
    """Content hash of the R&D ``splits.npz`` (``gaehep.data.splits.content_hash``); None if it does not exist."""
    from gaehep.data.splits import content_hash  # local import: gaehep.data.splits imports this module

    try:
        return content_hash()
    except FileNotFoundError:
        return None


def run_metadata() -> dict[str, Any]:
    """Provenance stamped into every results file."""
    meta: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "git": git_revision(),
        "splits_sha256": splits_sha256(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host": platform.node(),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["torch_threads"] = torch.get_num_threads()
    except ImportError:  # pragma: no cover
        pass
    return meta


class Timer:
    """Context manager measuring wall time: ``with Timer() as t: ...; t.seconds``."""

    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self.start
