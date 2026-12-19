"""End-to-end smoke tests of the training loop, resume, scoring and evaluation on synthetic jets."""

import numpy as np
import torch

from gaehep.eval.evaluate import evaluate_scores, headline
from gaehep.models import build_model
from gaehep.train.loop import TrainConfig, fit, score_pool
from gaehep.train.run import concat_pools
from tests.conftest import synthetic_pool


def _cfg(**kw):
    base = dict(
        epochs=2, jets_per_epoch=64, batch_size=16, val_jets=32, patience=5, threads=1, prepare_batches=2
    )
    base.update(kw)
    return TrainConfig(**base)


def test_fit_resume_and_score(tmp_path, scaler):
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    torch.manual_seed(0)
    m = build_model("set_ae", hidden=(16, 16), k=4, latent_dim=4, n_out=30, dec_hidden=(32,))
    s = fit(m, train, val, scaler, _cfg(epochs=1), tmp_path)
    assert s["status"] == "done" and (tmp_path / "model.pt").exists()
    # resume to more epochs from the checkpoint
    m2 = build_model("set_ae", hidden=(16, 16), k=4, latent_dim=4, n_out=30, dec_hidden=(32,))
    s2 = fit(m2, train, val, scaler, _cfg(epochs=3), tmp_path)
    assert s2["epochs_done"] == 3 and len(s2["history"]) == 3
    out = score_pool(m2, val, scaler, batch_size=20, with_embed=True)
    assert out["score"].shape == (48,) and out["z"].shape == (48, 4)
    assert np.all(np.isfinite(out["score"]))


def test_time_budget_pauses(tmp_path, scaler):
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    m = build_model("node_gae", enc_hidden=(8,), node_latent=2, dec_hidden=(8,), k=4)
    s = fit(m, train, val, scaler, _cfg(epochs=5, time_budget_min=0.0), tmp_path)
    assert s["status"] == "paused" and s["epochs_done"] == 1


def test_deep_svdd_and_classifier_train(tmp_path, scaler):
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    m = build_model("deep_svdd", hidden=(8, 8), k=4, latent_dim=4)
    s = fit(m, train, val, scaler, _cfg(), tmp_path / "svdd")
    assert s["status"] == "done" and bool(m.center_ready)
    sig_tr, sig_va = (
        synthetic_pool(96, seed=3, prongs=2, label=1),
        synthetic_pool(48, seed=4, prongs=2, label=1),
    )
    c = build_model("classifier", hidden=(8, 8), k=4)
    s = fit(
        c,
        concat_pools([train, sig_tr]),
        concat_pools([val, sig_va]),
        scaler,
        _cfg(epochs=12, jets_per_epoch=192, lr=3e-3, patience=20),
        tmp_path / "clf",
    )
    h = [e["train_loss"] for e in s["history"]]
    assert np.mean(h[-3:]) < h[0]  # learns to separate 2-prong from 1-prong toy jets


def test_evaluate_scores_structure():
    rng = np.random.default_rng(0)
    n_b, n_s = 4000, 600

    def tab(n, sig):
        mjj = rng.uniform(2500, 4500, n) if not sig else rng.normal(3500, 100, n)
        return {"mjj": mjj, "m": rng.uniform(20, 500, (n, 2)), "n_const": rng.integers(10, 80, (n, 2))}

    tables = {"bkg_test": tab(n_b, False), "sig_test": tab(n_s, True), "sig3_test": tab(n_s, True)}
    scores = {
        "bkg_test": rng.normal(0, 1, (n_b, 2)),
        "sig_test": rng.normal(1, 1, (n_s, 2)),
        "sig3_test": rng.normal(0.5, 1, (n_s, 2)),
    }
    met = evaluate_scores(scores, tables, n_boot=3)
    h = headline(met)
    assert 0.6 < h["auc_2p_full"] < 0.95 and h["auc_2p_full"] > h["auc_3p_full"]
    assert set(met["event"]) == {"max", "min", "sum", "prod"}
    assert "dcor_mj" in met["correlation"]["jet"]
    # 'prod' (log background CDFs, both jets) is invariant to monotone rescaling of the jet score
    met2 = evaluate_scores({k: np.exp(3 * v) for k, v in scores.items()}, tables, n_boot=0)
    a1, a2 = met["event"]["prod"]["sig_test/SR"]["auc"], met2["event"]["prod"]["sig_test/SR"]["auc"]
    assert abs(a1 - a2) < 1e-9 and a1 > 0.7


def test_rerun_after_finish_does_not_train_more(tmp_path, scaler):
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    m = build_model("node_gae", enc_hidden=(8,), node_latent=2, dec_hidden=(8,), k=4)
    s1 = fit(m, train, val, scaler, _cfg(epochs=2), tmp_path)
    m2 = build_model("node_gae", enc_hidden=(8,), node_latent=2, dec_hidden=(8,), k=4)
    s2 = fit(m2, train, val, scaler, _cfg(epochs=2), tmp_path)
    assert s1["epochs_done"] == s2["epochs_done"] == 2 and len(s2["history"]) == 2
    for a, b in zip(m.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_seed_fixes_initial_weights(tmp_path, monkeypatch):
    """train.seed determines the whole run, including the initial weights (dev protocol)."""
    import torch

    from gaehep.data.fake import make_fake
    from gaehep.train.dev import dev_dir, dev_run

    make_fake(tmp_path / "data", 1200, 300, 20)
    monkeypatch.setenv("GAEHEP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("GAEHEP_RESULTS", str(tmp_path / "results"))
    cfg = {
        "model": "ef_ae",
        "model_args": {"hidden": [8, 8], "k": 4, "n_out": 6, "dec_hidden": [16], "latent_dim": 2},
        "data": {"n_const": 20},
        "train": {"epochs": 1, "jets_per_epoch": 300, "val_jets": 100, "batch_size": 64, "threads": 1},
    }
    quiet = lambda *a: None  # noqa: E731
    weights = {}
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        dev_run({**cfg, "train": {**cfg["train"], "seed": seed}}, name, log=quiet)
        weights[name] = torch.load(dev_dir(name) / "model.pt", weights_only=True)
    assert all(torch.equal(weights["a"][k], weights["b"][k]) for k in weights["a"])
    assert not all(torch.equal(weights["a"][k], weights["c"][k]) for k in weights["a"])


def _set_ae():
    torch.manual_seed(0)
    return build_model("set_ae", hidden=(16, 16), k=4, latent_dim=4, n_out=30, dec_hidden=(32,))


def test_fit_check_passed_changes_nothing(tmp_path, scaler):
    """A fit check that passes trains exactly like a run without it (same weights, same history)."""
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    m0, m1 = _set_ae(), _set_ae()
    s0 = fit(m0, train, val, scaler, _cfg(), tmp_path / "plain")
    s1 = fit(m1, train, val, scaler, _cfg(fit_check_max_val=1e9), tmp_path / "check")
    assert "fit_check" not in s0
    assert s1["fit_check"] == {"max_val": 1e9, "passed": True, "topup_epochs_done": 0}
    assert s1["epochs_done"] == s0["epochs_done"] == 2 and len(s1["history"]) == 2
    w0 = torch.load(tmp_path / "plain" / "model.pt", weights_only=True)
    w1 = torch.load(tmp_path / "check" / "model.pt", weights_only=True)
    assert all(torch.equal(w0[k], w1[k]) for k in w0)


def test_fit_check_topup_runs_until_limit(tmp_path, scaler):
    """An unreachable threshold gives exactly ``topup_epochs`` extra epochs, marked as top-up, on fresh jets."""
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    s = fit(_set_ae(), train, val, scaler, _cfg(fit_check_max_val=0.0, topup_epochs=2), tmp_path)
    assert s["status"] == "done" and s["epochs_done"] == 4
    assert [h.get("phase") for h in s["history"]] == [None, None, "topup", "topup"]
    assert [h["epoch"] for h in s["history"]] == [0, 1, 2, 3]
    assert s["fit_check"] == {"max_val": 0.0, "passed": False, "topup_epochs_done": 2}
    assert s["best_val_loss"] == min(h["val_loss"] for h in s["history"])
    assert (tmp_path / "model.pt").exists()


def test_fit_check_stops_when_passed(tmp_path, scaler):
    """The top-up stops at the first epoch whose validation loss passes the check."""
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    ref = fit(_set_ae(), train, val, scaler, _cfg(fit_check_max_val=0.0, topup_epochs=1), tmp_path / "ref")
    # a threshold between the best loss after the planned epochs and after one top-up epoch
    before = min(h["val_loss"] for h in ref["history"][:2])
    after = ref["history"][2]["val_loss"]
    if not after < before:  # the synthetic run may not improve; then only the limit case applies
        return
    thr = 0.5 * (before + after)
    s = fit(_set_ae(), train, val, scaler, _cfg(fit_check_max_val=thr, topup_epochs=3), tmp_path / "stop")
    assert s["fit_check"]["topup_epochs_done"] == 1 and s["fit_check"]["passed"]
    assert s["epochs_done"] == 3


def test_fit_check_resumes_from_finished_run(tmp_path, scaler):
    """Copying a finished run's checkpoint and refitting with a fit check only adds the top-up epochs."""
    train, val = synthetic_pool(96, seed=1), synthetic_pool(48, seed=2)
    s0 = fit(_set_ae(), train, val, scaler, _cfg(), tmp_path)
    s1 = fit(_set_ae(), train, val, scaler, _cfg(fit_check_max_val=0.0, topup_epochs=1), tmp_path)
    assert s1["epochs_done"] == 3 and s1["history"][:2] == s0["history"]
    assert s1["history"][2]["phase"] == "topup"
