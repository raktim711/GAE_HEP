"""Summarise the IRC-safe, 100-constituent seed experiment (four training variants, seeds 1-5).

The results folder is laid out like the repository's ``results/``: dev runs live in
``<results>/dev/irc100_<v>_dev_s<s>/`` (``history.json``, ``dev_metrics.json``) and test runs in
``<results>/runs/irc100_<v>_s<s>/metrics.json``. Variants are ``e2`` (2 epochs, status quo), ``fc`` (2 epochs plus a
fit check), ``e3`` (3 epochs) and ``wu10`` (2 epochs, 10 % warm-up). A missing run (for example after a time-out) is
skipped and marked as missing. A seed that passed the fit check is not rerun, so its ``fc`` values are the ``e2``
values of the same seed; the seeds that were topped up are read from ``<results>/study/irc100_fit_check.json``. If
that file is absent, existing ``fc`` runs count as topped up and the other seeds fall back to ``e2``.

The script writes ``<results>/study/irc100_seed_fix.json`` (per-seed rows and per-variant aggregates: n, mean,
standard deviation with ddof=1, minimum and worst seed) and ``<results>/study/irc100_seed_fix.md`` (a per-variant
and a per-seed table), and prints the Markdown. Usage: ``python scripts/irc100_seed_summary.py [RESULTS_DIR]``; the
default is the environment variable ``GAEHEP_RESULTS``, else ``./results``. For the validation loss the worst seed is
the highest value; for every other quantity it is the lowest.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

VARIANTS = {
    "e2": "2 epochs (status quo)",
    "fc": "2 epochs + fit check",
    "e3": "3 epochs",
    "wu10": "2 epochs, 10 % warm-up",
}
SEEDS = (1, 2, 3, 4, 5)
HEADLINE_KEYS = (
    "auc_2p_SR",
    "maxsic_2p_SR",
    "rej30_2p_SR",
    "auc_3p_SR",
    "maxsic_3p_SR",
    "rej30_3p_SR",
)
QUANTITIES = (
    "val_loss",
    "topup_epochs",
    "dev_auc",
    "dev_max_sic",
    *HEADLINE_KEYS,
)
# Quantities for which a larger value is worse.
HIGHER_IS_WORSE = {"val_loss"}


def _load(path: Path):
    """Return the parsed JSON file, or None if it is missing or unreadable."""
    try:
        with path.open() as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def read_run(results: Path, variant: str, seed: int) -> dict | None:
    """Read one run (dev and test files); None if no file exists at all."""
    dev_dir = results / "dev" / f"irc100_{variant}_dev_s{seed}"
    history = _load(dev_dir / "history.json")
    dev = _load(dev_dir / "dev_metrics.json")
    test = _load(results / "runs" / f"irc100_{variant}_s{seed}" / "metrics.json")
    if history is None and dev is None and test is None:
        return None
    row: dict = dict.fromkeys(QUANTITIES)
    if history is not None:
        row["val_loss"] = history.get("best_val_loss")
        row["epochs_done"] = history.get("epochs_done")
        row["topup_epochs"] = (history.get("fit_check") or {}).get("topup_epochs_done", 0)
    if dev is not None:
        sr = (dev.get("metrics") or {}).get("SR/prod") or {}
        row["dev_auc"] = sr.get("auc")
        row["dev_max_sic"] = sr.get("max_sic")
    if test is not None:
        headline = test.get("headline") or {}
        for key in HEADLINE_KEYS:
            row[key] = headline.get(key)
    return row


def build_rows(results: Path) -> list[dict]:
    """Collect per-seed rows for all variants, applying the fit-check fall-back rule for ``fc``."""
    fit_check = _load(results / "study" / "irc100_fit_check.json")
    topped_up = set(fit_check.get("topped_up", [])) if fit_check else None
    passed = set(fit_check.get("passed_without_topup", [])) if fit_check else set()
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            source = variant
            if variant == "fc":
                if topped_up is not None and seed in topped_up:
                    source = "fc"
                elif topped_up is not None and seed in passed:
                    source = "e2"
                elif read_run(results, "fc", seed) is not None:
                    source = "fc"
                else:
                    source = "e2"
            run = read_run(results, source, seed)
            row = {"variant": variant, "seed": seed, "source": source}
            if run is None:
                row["status"] = "missing"
                row.update(dict.fromkeys(QUANTITIES))
            else:
                row["status"] = "ok" if all(run[k] is not None for k in QUANTITIES) else "partial"
                row.update(run)
            rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> dict:
    """Per-variant aggregates (n, mean, sd with ddof=1, min, worst seed) for every quantity."""
    out: dict = {}
    for variant in VARIANTS:
        sub = [r for r in rows if r["variant"] == variant]
        agg: dict = {"seeds_present": [r["seed"] for r in sub if r["status"] != "missing"]}
        for q in QUANTITIES:
            pairs = [(r["seed"], float(r[q])) for r in sub if r[q] is not None]
            if not pairs:
                agg[q] = {"n": 0, "mean": None, "sd": None, "min": None, "worst_seed": None}
                continue
            vals = np.array([v for _, v in pairs])
            worst = np.argmax(vals) if q in HIGHER_IS_WORSE else np.argmin(vals)
            agg[q] = {
                "n": len(vals),
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                "min": float(vals.min()),
                "worst_seed": pairs[int(worst)][0],
            }
        out[variant] = agg
    return out


def _num(x, nd: int) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ms(a: dict, nd: int) -> str:
    if a["n"] == 0:
        return "n/a"
    if a["sd"] is None:
        return f"{a['mean']:.{nd}f}"
    return f"{a['mean']:.{nd}f} ± {a['sd']:.{nd}f}"


def _worst(a: dict, nd: int) -> str:
    return "n/a" if a["n"] == 0 else f"{a['min']:.{nd}f} (s{a['worst_seed']})"


def _seed_list(seeds: list[int]) -> str:
    return ",".join(str(s) for s in seeds) if seeds else "none"


def to_markdown(rows: list[dict], agg: dict) -> str:
    """Render the per-variant and per-seed tables."""
    lines = [
        "# IRC-safe encoder, 100 constituents: seed experiment",
        "",
        "## Per variant",
        "",
        "| Variant | Seeds | Val loss | Dev AUC | Test 2-prong AUC | Worst-seed 2-prong AUC | "
        "2-prong max SIC | 1/ε_B at ε_S = 0.3 | 3-prong AUC | Worst-seed 3-prong AUC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v, label in VARIANTS.items():
        a = agg[v]
        lines.append(
            f"| {label} | {_seed_list(a['seeds_present'])} | {_ms(a['val_loss'], 3)} | {_ms(a['dev_auc'], 3)} | "
            f"{_ms(a['auc_2p_SR'], 3)} | {_worst(a['auc_2p_SR'], 3)} | {_num(a['maxsic_2p_SR']['mean'], 2)} | "
            f"{_num(a['rej30_2p_SR']['mean'], 1)} | {_ms(a['auc_3p_SR'], 3)} | {_worst(a['auc_3p_SR'], 3)} |"
        )
    lines += [
        "",
        "Mean ± standard deviation (ddof=1) over the seeds present; the worst seed is shown in brackets. "
        "Max SIC and 1/ε_B are means.",
        "",
        "## Per seed",
        "",
        "| Variant | Seed | Val loss | Top-up epochs | Dev AUC | Test 2-prong AUC | Test 3-prong AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        label = VARIANTS[r["variant"]]
        if r["status"] == "missing":
            lines.append(f"| {label} | {r['seed']} | missing | missing | missing | missing | missing |")
            continue
        if r["source"] != r["variant"]:
            label += f" (= {r['source']})"
        topup = "n/a" if r["topup_epochs"] is None else str(r["topup_epochs"])
        lines.append(
            f"| {label} | {r['seed']} | {_num(r['val_loss'], 3)} | {topup} | {_num(r['dev_auc'], 3)} | "
            f"{_num(r['auc_2p_SR'], 3)} | {_num(r['auc_3p_SR'], 3)} |"
        )
    lines += ["", "(= e2): the seed passed the fit check, so the e2 run of the same seed is used.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    results = Path(args[0] if args else os.environ.get("GAEHEP_RESULTS", "results"))
    rows = build_rows(results)
    agg = aggregate(rows)
    md = to_markdown(rows, agg)
    study = results / "study"
    study.mkdir(parents=True, exist_ok=True)
    payload = {"variants": VARIANTS, "seeds": list(SEEDS), "rows": rows, "aggregates": agg}
    (study / "irc100_seed_fix.json").write_text(json.dumps(payload, indent=2))
    (study / "irc100_seed_fix.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
