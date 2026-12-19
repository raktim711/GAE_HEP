"""Command-line entry point: ``gaehep <command> ...`` (see ``gaehep -h``).

``gaehep eval-scores FILE --out DIR`` evaluates any per-event scores, without the LHCO tables of a run:
FILE is a ``.npz`` or a ``.csv`` with a header line holding a score column (``--score-key``, default
``score``), a 0/1 label column (``--label-key``, 1 = signal, default ``label``) and optionally an m_jj
column in GeV (``--mjj-key``, default ``mjj``; if the file has no such column, or ``--mjj-key ''``, only
full-range metrics are computed).  With m_jj, metrics are also given inside the SR (``--sr``, default
3300,3700) together with the m_jj sculpting JSD.  Larger scores must be more signal-like.  DIR receives
``metrics.json`` (``gaehep.eval.score_file.evaluate_score_arrays``) and ``rejection.png``, ``sic.png``,
``score_hist.png``; ``--name`` (default: FILE's stem) labels the figures and ``metrics.json``, and
``--n-boot`` sets the bootstrap resamples (0 = none).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml


class _CliLoader(yaml.SafeLoader):
    """PyYAML's safe YAML 1.1 typing plus YAML 1.2 floats, for values typed on the command line.

    YAML 1.1 floats need a '.' and a signed exponent, so ``1e-3``, ``1.0e3`` and ``-.5`` would load as
    strings.  The added resolver accepts a YAML 1.2 float containing a '.' or an exponent ('09' stays a
    string).  It runs after PyYAML's own resolvers, so everything they type keeps its type, and like
    them it only sees plain scalars: a quoted ``'1e-3'`` is still a string.
    """


_CliLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^(?=.*[.eE])[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?$"),
    list("-+.0123456789"),
)


def _yaml(text: str) -> Any:
    """A YAML value given on the command line (``--set`` values, ``--grid``)."""
    return yaml.load(text, Loader=_CliLoader)


def _parse_set(item: str) -> tuple[str, Any]:
    """One ``--set key=value`` -> (dotted key, YAML-typed value); ``key=`` gives None."""
    key, eq, raw = item.partition("=")
    if not eq or not key:
        raise SystemExit(f"--set expects key=value, got {item!r}")
    return key, _yaml(raw)


def _set(cfg: dict[str, Any], dotted: str) -> None:
    """Apply one ``--set a.b.c=value`` to a config, creating the nested dicts that are missing."""
    key, val = _parse_set(dotted)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = val


def _log(*args: object) -> None:
    print(*args, flush=True)


def _eval_scores(a: argparse.Namespace) -> int:
    from gaehep.config import SR_MJJ
    from gaehep.eval.score_file import evaluate_score_arrays, load_score_file

    try:
        lo, hi = SR_MJJ if a.sr is None else (float(x) for x in a.sr.split(","))
    except ValueError:
        raise SystemExit(f"--sr expects lo,hi in GeV, got {a.sr!r}") from None
    if not lo < hi:
        raise SystemExit(f"--sr expects lo < hi, got {a.sr!r}")
    name = a.name or a.file.stem
    try:
        cols = load_score_file(a.file, (a.score_key, a.label_key), optional=(a.mjj_key,) if a.mjj_key else ())
        if a.mjj_key and a.mjj_key not in cols:
            _log(f"[{name}] no {a.mjj_key!r} column in {a.file}: full-range metrics only")
        res = evaluate_score_arrays(
            cols[a.score_key],
            cols[a.label_key],
            cols.get(a.mjj_key),
            sr=(lo, hi),
            n_boot=a.n_boot,
            name=name,
            out_dir=a.out,
        )
    except (OSError, ValueError) as err:
        raise SystemExit(f"eval-scores: {err}") from None
    for region in ("full", "SR"):
        if region in res:
            r = res[region]
            _log(
                f"[{name}] {region}: {r['n_sig']} sig / {r['n_bkg']} bkg  AUC {r['auc']:.4f}  "
                f"max SIC {r['max_sic']:.2f} (eps_S {r['eff_s_at_max_sic']:.2f})  1/eps_B@0.3 {r['rej@0.3']:.3g}"
            )
    print(a.out / "metrics.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(
        prog="gaehep", description="Graph autoencoders for LHC Olympics anomaly detection"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("download", "preprocess", "tables", "splits", "tau"):
        sub.add_parser(name, add_help=False)
    t = sub.add_parser("train", help="train (+score +evaluate) a model from a YAML config")
    t.add_argument("config", type=Path)
    t.add_argument("--name", default=None)
    t.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=5")
    t.add_argument("--stages", default="train,score,evaluate")
    d = sub.add_parser("dev", help="fast development run: train + metrics on validation splits only")
    d.add_argument("config", type=Path)
    d.add_argument("--name", default=None)
    d.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=5")
    d.add_argument("--bkg-events", type=int, default=None, help="background-validation events to score")
    ra = sub.add_parser("restore-archive", help="restore the archived checkpoints / figures from git history")
    ra.add_argument("--what", choices=("models", "figures", "all"), default="all")
    sub.add_parser("dev-report", help="table of all dev runs -> results/dev/summary.md")
    sub.add_parser("dev-rescore", help="recompute dev metrics from saved validation scores")
    de = sub.add_parser("dev-eval", help="dev metrics (validation splits) of a fully trained run")
    de.add_argument("run")
    sub.add_parser("dev-baselines", help="single-observable references under the dev protocol")
    pr = sub.add_parser("promote", help="score + evaluate a dev-protocol model on the test splits")
    pr.add_argument("dev_run")
    pr.add_argument("name")
    rc = sub.add_parser("recon", help="input vs reconstruction figure of a (dev) run directory")
    rc.add_argument("run_dir", type=Path)
    dk = sub.add_parser(
        "dev-kme", help="training-free kernel-embedding kNN / Mahalanobis scores (dev entries)"
    )
    dk.add_argument("name")
    dk.add_argument("--bank-jets", type=int, default=100_000)
    dk.add_argument("--n-pca", type=int, default=64)
    dk.add_argument("-k", type=int, default=10)
    dk.add_argument("--dim", type=int, default=128, help="random Fourier features per kernel scale")
    dk.add_argument("--bank-mjj", default=None, help="restrict the bank to an m_jj window, e.g. 3300,3700")
    dpf = sub.add_parser("dev-profile", help="GMM / Mahalanobis density of a dev model's error profile")
    dpf.add_argument("run")
    dpf.add_argument("--out", default=None)
    dpf.add_argument("--components", type=int, default=6)
    dn = sub.add_parser("dev-ensemble", help="rank ensemble of dev entries (seeds, or rec + KL scores)")
    dn.add_argument("runs", nargs="+")
    dn.add_argument("--out", required=True)
    df = sub.add_parser("dev-flow", help="latent-flow variants of a dev run")
    df.add_argument("run")
    df.add_argument("--kinds", default="flow,cflow,eflow", help="comma list of flow, cflow, eflow")
    for name in ("evaluate", "flow", "qn"):
        s = sub.add_parser(name)
        s.add_argument("run")
        if name == "flow":
            s.add_argument("--conditional", action="store_true", help="p(z | log m_j, log pT_j)")
    sw = sub.add_parser("sweep", help="dev-protocol grid sweep -> seed confirmation -> test evaluation")
    sw.add_argument("config", type=Path)
    sw.add_argument("--prefix", default="sw")
    sw.add_argument("--device", default="auto")
    sw.add_argument("--threads", type=int, default=1)
    sw.add_argument("--budget-hours", type=float, default=8.0)
    sw.add_argument("--grid", default=None, help='YAML dict, e.g. "{latent_dim: [4], beta: [0.001], ...}"')
    sw.add_argument("--top-k", type=int, default=3)
    sw.add_argument("--seeds", type=int, default=3)
    sw.add_argument("--final-seeds", type=int, default=5)
    sw.add_argument(
        "--score",
        default="rec",
        choices=["rec", "ens", "best"],
        help="rank by the reconstruction score, the rec+KL rank ensemble, or the better of the two",
    )
    sw.add_argument("--set", action="append", default=[], help="fixed override, e.g. data.n_const=100")
    co = sub.add_parser("collapse", help="node-embedding collapse of the legacy GAE on real jets")
    co.add_argument("--dev-runs", nargs="*", default=[])
    wk = sub.add_parser("weak", help="idealised weak supervision (IAD) on a run's jet latents vs HL4")
    wk.add_argument("run")
    wk.add_argument("--n-models", type=int, default=5)
    wk.add_argument("--n-inj", default="150,300,600,1200,3000", help="injected signal events in the SR")
    wk.add_argument("--reps", type=int, default=3)
    bh = sub.add_parser("bumphunt", help="sideband-fit bump hunt using a run's event scores")
    bh.add_argument("run")
    bh.add_argument("--agg", default="max", choices=["max", "min", "sum", "prod"])
    bh.add_argument("--mode", default="fixed", choices=["fixed", "qr"], help="fixed or m_jj-dependent cut")
    e = sub.add_parser("ensemble")
    e.add_argument("runs", nargs="+")
    e.add_argument("--out", required=True)
    sub.add_parser("baselines")
    ob = sub.add_parser(
        "obs-baselines", help="single-observable baselines as runs study_obs_{mj,nconst,tau21,tau32}"
    )
    ob.add_argument("--prefix", default="study", help="run names <prefix>_obs_*")
    ob.add_argument("--tau", default="official", choices=["official", "computed"])
    hd = sub.add_parser(
        "hl-density", help="flow on (log m_J, log pT_J, tau21, tau32, log n_const) -> study_hldensity_s<seed>"
    )
    hd.add_argument("--seed", type=int, required=True)
    hd.add_argument("--epochs", type=int, default=60, help="maximum epochs (early stopping on bkg_val)")
    hd.add_argument("--threads", type=int, default=1)
    hd.add_argument("--name", default=None, help="run name (default study_hldensity_s<seed>)")
    hd.add_argument("--tau", default="official", choices=["official", "computed"])
    ek = sub.add_parser(
        "efp-knn", help="training-free EFP k-NN distance to background-training jets -> study_efpknn"
    )
    ek.add_argument("-k", type=int, default=10)
    ek.add_argument("--n-ref", type=int, default=100_000, help="reference jets drawn from bkg_train")
    ek.add_argument("--threads", type=int, default=1)
    ek.add_argument("--name", default="study_efpknn")
    pb = sub.add_parser(
        "probes", help="ridge / MLP regressions of jet observables on a run's latents -> probes.json"
    )
    pb.add_argument("run")
    ip = sub.add_parser(
        "irc-probe", help="score stability under splittings, soft emissions and re-ordering -> irc_probe.json"
    )
    ip.add_argument("runs", nargs="+", metavar="RUN")
    ip.add_argument(
        "-k", type=int, default=None, help="k of the k-NN tie count (default: the model's k, else 8)"
    )
    st = sub.add_parser(
        "study-table", help="table, csv and significance contrasts of the runs named <prefix>*"
    )
    st.add_argument("prefix")
    st.add_argument(
        "--n-boot", type=int, default=200, help="paired-bootstrap resamples (the protocol uses 200)"
    )
    bd = sub.add_parser(
        "bb-diagnose", help="what drives a black-box result: observables, score shift, mass correlation"
    )
    bd.add_argument("runs", nargs="+", metavar="RUN")
    bd.add_argument("--sample", default="bb3", choices=["bb1", "bb2", "bb3"])
    ph = sub.add_parser(
        "posthoc", help="post-hoc robustness of the hypothesis verdicts -> <prefix>_posthoc.{md,json}"
    )
    ph.add_argument("--prefix", default="study")
    ph.add_argument("--curves", default="stct", help="prefix of the training-length runs ('' to skip)")
    ph.add_argument("--ablations", default="stat", help="prefix of the scored ablation runs ('' to skip)")
    sub.add_parser(
        "audit-followup", help="bias-audit follow-up analyses (D9) -> results/study/audit_followup.*"
    )
    mc = sub.add_parser(
        "mass-corr", help="Spearman(jet score, m_J) on R&D bkg_test jets -> <run>/mass_corr.json"
    )
    mc.add_argument("runs", nargs="+", metavar="RUN")
    mc.add_argument("--events", type=int, default=5000)
    rs = sub.add_parser(
        "rnd-scan",
        help="BB1 train-on-data bump hunt without signal, window scan + toys -> <run>/rnd_scan.json",
    )
    rs.add_argument("runs", nargs="+", metavar="RUN")
    rs.add_argument("--toys", type=int, default=1000)
    pp = sub.add_parser(
        "prepare-run",
        help="copy committed weights into a run dir and write its bkg_val scores (for score-sample)",
    )
    pp.add_argument("runs", nargs="+", metavar="RUN")
    bs = sub.add_parser(
        "bb-scan", help="window scan + toys of a black box from <run>/<sample>_scores.npz (all events)"
    )
    bs.add_argument("runs", nargs="+", metavar="RUN")
    bs.add_argument("--sample", required=True, choices=["bb1", "bb2", "bb3"])
    bs.add_argument("--toys", type=int, default=1000)
    bm = sub.add_parser(
        "bb1-mass-check", help="BB1 AUC in the window at fixed jet masses -> <run>/bb1_mass.json"
    )
    bm.add_argument("runs", nargs="+", metavar="RUN")
    ss = sub.add_parser(
        "score-sample", help="score a trained run on a black box -> bb<i>_scores.npz, bb<i>_metrics.json"
    )
    ss.add_argument("run")
    ss.add_argument("--sample", required=True, choices=["bb1", "bb2", "bb3"])
    ss.add_argument(
        "--subsample", action="store_true", help="the box's _test_sub split (200k background + all signal)"
    )
    ss.add_argument("--chunk", type=int, default=50_000, help="events per resumable scoring chunk")
    ss.add_argument("--n-boot", type=int, default=30, help="bootstrap resamples of AUC / max SIC (0 = none)")
    ss.add_argument(
        "--rescore", action="store_true", help="score again even if bb<i>_scores.npz is up to date"
    )
    cmp_ = sub.add_parser("compare", help="overlay ROC/SIC curves of several runs")
    cmp_.add_argument("runs", nargs="+")
    cmp_.add_argument("--out", type=Path, required=True)
    cmp_.add_argument("--agg", default="max")
    cmp_.add_argument("--region", default="SR")
    sub.add_parser("report")
    es = sub.add_parser("eval-scores", help="metrics + figures of per-event scores in a .npz / .csv file")
    es.add_argument("file", type=Path)
    es.add_argument("--out", type=Path, required=True)
    es.add_argument("--score-key", default="score")
    es.add_argument("--label-key", default="label", help="0 = background, 1 = signal")
    es.add_argument("--mjj-key", default="mjj", help="m_jj [GeV]; skipped if absent from the file")
    es.add_argument("--name", default=None, help="figure titles and metrics name (default: file stem)")
    es.add_argument("--sr", default=None, help="SR m_jj window lo,hi [GeV] (default: 3300,3700)")
    es.add_argument("--n-boot", type=int, default=30)

    if argv and argv[0] in ("download", "preprocess", "tables", "splits", "tau"):
        mod = {
            "download": "gaehep.data.download",
            "preprocess": "gaehep.data.preprocess",
            "tables": "gaehep.data.tables",
            "tau": "gaehep.data.nsubjettiness",
            "splits": "gaehep.data.splits",
        }[argv[0]]
        import importlib

        return importlib.import_module(mod).main(argv[1:])

    a = p.parse_args(argv)
    if a.cmd == "eval-scores":  # before importing the training code (torch): this needs only numpy
        return _eval_scores(a)
    if a.cmd == "restore-archive":
        from gaehep.archive import restore_archive

        try:
            n = restore_archive(a.what)
        except (RuntimeError, ValueError) as err:
            raise SystemExit(str(err)) from None
        print(f"restored {n} files ({a.what})")
        return 0
    if a.cmd == "study-table":
        from gaehep.eval.study import study_table

        try:
            for path in study_table(a.prefix, n_boot=a.n_boot, log=_log).values():
                print(path)
        except FileNotFoundError as err:
            raise SystemExit(f"study-table: {err}") from None
        return 0
    if a.cmd in ("audit-followup", "mass-corr", "rnd-scan", "prepare-run", "bb-scan", "bb1-mass-check"):
        from gaehep.eval import followup as FU

        if a.cmd == "prepare-run":
            for r in a.runs:
                FU.prepare_run(r, log=_log)
        elif a.cmd == "bb-scan":
            for r in a.runs:
                FU.bb_scan(r, a.sample, n_toys=a.toys, log=_log)
        elif a.cmd == "bb1-mass-check":
            for r in a.runs:
                FU.bb1_mass_check(r, log=_log)
        elif a.cmd == "audit-followup":
            for path in FU.followup(log=_log).values():
                print(path)
        elif a.cmd == "mass-corr":
            for r in a.runs:
                FU.mass_corr(r, n_events=a.events, log=_log)
        else:
            for r in a.runs:
                FU.rnd_scan(r, n_toys=a.toys, log=_log)
        return 0
    if a.cmd == "posthoc":
        from gaehep.eval.posthoc import posthoc

        try:
            for path in posthoc(a.prefix, a.curves, log=_log, ablations=a.ablations).values():
                print(path)
        except ValueError as err:
            raise SystemExit(f"posthoc: {err}") from None
        return 0
    from gaehep.train import run as R

    if a.cmd == "train":
        cfg = yaml.safe_load(a.config.read_text())
        for s in a.set:
            _set(cfg, s)
        name = a.name or a.config.stem
        summary = R.run(cfg, name, stages=tuple(a.stages.split(",")), log=_log)
        print(f"[{name}] status: {summary.get('status')}")
    elif a.cmd == "dev":
        from gaehep.train.dev import DEV_TRAIN, dev_run

        cfg = yaml.safe_load(a.config.read_text())
        cfg.setdefault("train", {}).update(DEV_TRAIN)
        for s in a.set:
            _set(cfg, s)
        res = dev_run(cfg, a.name or a.config.stem, bkg_events=a.bkg_events, log=_log)
        print(f"[dev:{a.name or a.config.stem}] status: {res.get('status', 'done')}")
    elif a.cmd == "dev-eval":
        from gaehep.train.dev import dev_eval_run

        dev_eval_run(a.run, log=_log)
    elif a.cmd == "dev-kme":
        from gaehep.train.dev import dev_kme

        win = tuple(float(x) for x in a.bank_mjj.split(",")) if a.bank_mjj else None
        dev_kme(
            a.name, bank_jets=a.bank_jets, n_pca=a.n_pca, k=a.k, dim_per_scale=a.dim, bank_mjj=win, log=_log
        )
    elif a.cmd == "dev-profile":
        from gaehep.train.dev import dev_profile

        dev_profile(a.run, a.out, n_components=a.components, log=_log)
    elif a.cmd == "dev-ensemble":
        from gaehep.train.dev import dev_ensemble

        dev_ensemble(a.runs, a.out, log=_log)
    elif a.cmd == "dev-flow":
        from gaehep.train.dev import dev_flow

        dev_flow(a.run, kinds=tuple(a.kinds.split(",")), log=_log)
    elif a.cmd == "recon":
        from gaehep.eval.recon import recon_figure

        print(recon_figure(a.run_dir))
    elif a.cmd == "promote":
        from gaehep.train.dev import promote

        promote(a.dev_run, a.name, log=_log)
    elif a.cmd == "dev-baselines":
        from gaehep.train.dev import dev_baselines

        dev_baselines(log=_log)
    elif a.cmd == "dev-rescore":
        from gaehep.train.dev import dev_rescore

        dev_rescore(log=_log)
    elif a.cmd == "dev-report":
        from gaehep.train.dev import dev_report

        print(dev_report())
    elif a.cmd == "evaluate":
        R.evaluate_run(a.run)
    elif a.cmd == "flow":
        R.latent_flow_variant(a.run, conditional=a.conditional)
    elif a.cmd == "qn":
        R.quantile_normalised_variant(a.run)
    elif a.cmd == "sweep":
        from gaehep.train.sweep import sweep

        fixed = {"train.device": a.device, "train.threads": a.threads}
        fixed.update(_parse_set(item) for item in a.set)
        sweep(
            str(a.config),
            prefix=a.prefix,
            grid=_yaml(a.grid) if a.grid else None,
            overrides=fixed,
            budget_hours=a.budget_hours,
            top_k=a.top_k,
            n_seeds=a.seeds,
            final_seeds=a.final_seeds,
            score=a.score,
            log=_log,
        )
    elif a.cmd == "collapse":
        from gaehep.eval.collapse import collapse_study

        collapse_study(dev_runs=tuple(a.dev_runs), log=_log)
    elif a.cmd == "weak":
        from gaehep.train.weak_run import weak_run

        weak_run(
            a.run,
            n_models=a.n_models,
            n_inj=tuple(int(x) for x in a.n_inj.split(",")),
            reps=tuple(range(a.reps)),
            log=_log,
        )
    elif a.cmd == "bumphunt":
        R.bumphunt_run(a.run, agg=a.agg, mode=a.mode)
    elif a.cmd == "ensemble":
        R.ensemble_variant(a.runs, a.out)
    elif a.cmd == "baselines":
        R.baselines()
    elif a.cmd == "bb-diagnose":
        from gaehep.eval.bbdiag import diagnose

        for path in diagnose(a.runs, a.sample, log=_log).values():
            print(path)
    elif a.cmd == "obs-baselines":
        from gaehep.baselines import run_obs_baselines

        run_obs_baselines(log=_log, prefix=a.prefix, tau=a.tau)
    elif a.cmd == "hl-density":
        from gaehep.baselines import run_hl_density

        run_hl_density(a.seed, name=a.name, epochs=a.epochs, threads=a.threads, log=_log, tau=a.tau)
    elif a.cmd == "efp-knn":
        from gaehep.baselines import run_efp_knn

        run_efp_knn(name=a.name, k=a.k, n_ref=a.n_ref, threads=a.threads, log=_log)
    elif a.cmd == "probes":
        from gaehep.eval.probes import probe

        probe(a.run, log=_log)
    elif a.cmd == "irc-probe":
        from gaehep.eval.irc_probe import main as irc_probe

        irc_probe(a.runs, k=a.k)
    elif a.cmd == "score-sample":
        from gaehep.eval.blackbox import score_sample

        score_sample(
            a.run,
            a.sample,
            subsample=a.subsample,
            chunk=a.chunk,
            n_boot=a.n_boot,
            rescore=a.rescore,
            log=_log,
        )
    elif a.cmd == "compare":
        from gaehep.eval.report import compare

        for p_ in compare(a.runs, a.out, agg=a.agg, region=a.region):
            print(p_)
    elif a.cmd == "report":
        from gaehep.eval.report import main as report

        print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
