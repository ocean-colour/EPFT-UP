"""Exploratory feature sweeps (after Stage 2 checkpoint 7, Billy): how fast and
how well does the model learn the Syn feature as its width, shape and depth
change, and as the encoder grows?

Every fit uses Stage 2's final setup (10,000 synthetic training spectra, 8,000
fitted and 2,000 for early stopping; same seeds) and logs the validation Syn
predictions each epoch. One baseline fit ("base": Gaussian dip sigma 8.5 nm,
d <= 0.6, d_model 64) is shared by all four sweeps:
    A width:  dip sigma 4.25, 8.5, 17, 34 nm
    B shape:  Gaussian; tilted (sigma 5 nm blue side, 12 nm red side);
              double (535 + 555 nm, sigma 5); double unequal (555 nm dip half)
    C size:   d_model 16, 32, 64, 128 (feed-forward 2 x d_model)
    D depth:  d <= 0.04, 0.10, 0.20, 0.60 (mean 2, 5, 10, 30 % of Rrs), with
              Syn = 3 + (1.2 / d_max) d so the Syn label range is unchanged
    C3:       sweep C with model/shuffle seeds 1 and 2 added (seed 0 reused);
              not run unless asked for (--sweep C3)
Each condition is scored on its own 500-spectrum test set (same seed, so the
same spectra and noise draws; only the feature differs), against the
noise-free truth, beside its Syn oracle bound.

Usage:
    python -m epft_up.claude_fun.scripts.stage2_feature_sweeps [--sweep A B C D C3]
        [--only base width_17 ...] [--evaluate-only] [--outdir DIR]
        [--scale 0.02 --epochs 3]          (smoke tests only)
Fits are cached in <outdir>/feature_sweeps/<name>/ and skipped if present.
"""
import argparse
import gc
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from epft_up.claude_fun.algorithm import (DEFAULT_MODEL, build_model, load_model,  # noqa: E402
                                          predict, save_model)
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root  # noqa: E402
from epft_up.claude_fun.synthetic import (DEFAULT_SYNTH, dip_profile,  # noqa: E402
                                          make_synthetic, master_grid, spectrum_model)

try:
    from epft_up.tests import cf_helpers  # noqa: E402
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
    import cf_helpers  # noqa: E402

CONDITIONS = {  # name: (synthetic overrides, model overrides)
    "base": ({}, {}),
    "width_4.25": ({"dip_sigma_nm": 4.25}, {}),
    "width_17": ({"dip_sigma_nm": 17.0}, {}),
    "width_34": ({"dip_sigma_nm": 34.0}, {}),
    "tilted": ({"dip_shape": "tilted"}, {}),
    "double": ({"dip_shape": "double"}, {}),
    "double_unequal": ({"dip_shape": "double", "dip_double_ratio": 0.5}, {}),
    "dmodel_16": ({}, {"d_model": 16, "ff_dim": 32}),
    "dmodel_32": ({}, {"d_model": 32, "ff_dim": 64}),
    "dmodel_128": ({}, {"d_model": 128, "ff_dim": 256}),
    "amp_0.04": ({"d_range": (0.0, 0.04), "syn_coef": 30.0}, {}),
    "amp_0.10": ({"d_range": (0.0, 0.10), "syn_coef": 12.0}, {}),
    "amp_0.20": ({"d_range": (0.0, 0.20), "syn_coef": 6.0}, {}),
}
# Sweep C repeated with more seeds (Billy, after the first sweeps): the
# model-initialisation and batch-shuffling seeds change; the data, split and
# everything else stay fixed. Seed 0 is the original sweep C fit.
FIT_OVERRIDES = {}
REPEAT_SEEDS = (1, 2)
C_SIZES = (16, 32, 64, 128)
for _dm in C_SIZES:
    for _s in REPEAT_SEEDS:
        _n = f"dmodel_{_dm}_s{_s}"
        CONDITIONS[_n] = ({}, {"d_model": _dm, "ff_dim": 2 * _dm, "seed": _s})
        FIT_OVERRIDES[_n] = {"seed": _s}


def _seed0_name(dm):
    return "base" if dm == 64 else f"dmodel_{dm}"


SWEEPS = {  # key: (title, x label, [(condition, x value or label)])
    "A": ("width", "dip σ (nm)",
          [("width_4.25", 4.25), ("base", 8.5), ("width_17", 17.0), ("width_34", 34.0)]),
    "B": ("shape", "dip shape",
          [("base", "Gaussian"), ("tilted", "tilted"), ("double", "double"),
           ("double_unequal", "double, unequal")]),
    "C": ("model size", "encoder width d_model",
          [("dmodel_16", 16), ("dmodel_32", 32), ("base", 64), ("dmodel_128", 128)]),
    "D": ("depth", "mean dip depth (% of Rrs)",
          [("amp_0.04", 2), ("amp_0.10", 5), ("amp_0.20", 10), ("base", 30)]),
    "C3": ("model size, 3 seeds", "encoder width d_model",
           [(n, dm) for dm in C_SIZES
            for n in [_seed0_name(dm)] + [f"dmodel_{dm}_s{s}" for s in REPEAT_SEEDS]]),
}
TAXA = ("Pro", "Syn", "Peuk")


def synth_cfg(name):
    return dict(DEFAULT_SYNTH, **CONDITIONS[name][0])


def model_cfg(name):
    return dict(DEFAULT_MODEL, **CONDITIONS[name][1])


def _train_val(name, scale=1.0):
    """Training spectra for a condition, split as in Stage 2 step 5."""
    n = max(int(round(DEFAULT_SYNTH["n_train"] * scale)), 80)
    train = make_synthetic(n, DEFAULT_SYNTH["seed_train"], synth_cfg(name))
    return cf_helpers.split_train_val(train, cf_helpers.DEFAULT_FIT["val_frac"])


def run_condition(name, root, scale=1.0, epochs=None):
    """Fit one condition with the validation trace (skipped if cached)."""
    run = os.path.join(root, name)
    if os.path.exists(os.path.join(run, "model.weights.h5")):
        print(f"{name}: cached, skipping fit")
        return
    fit_ds, val_ds = _train_val(name, scale)
    st = cf_helpers.fit_standardisation(fit_ds)
    settings = dict(cf_helpers.DEFAULT_FIT, **FIT_OVERRIDES.get(name, {}),
                    **({"epochs": epochs} if epochs else {}))
    print(f"{name}: {fit_ds.sizes['sample']} fitted, {val_ds.sizes['sample']} validation",
          flush=True)
    model, trace = build_model(model_cfg(name)), []
    hist = cf_helpers.fit(model, fit_ds, st, settings, val_ds=val_ds, verbose=True,
                          val_trace=trace)
    save_model(model, run)
    np.savez_compressed(os.path.join(run, "val_trace.npz"), mu=np.stack(trace),
                        station=val_ds["station"].values)
    with open(os.path.join(run, "fit.json"), "w") as fh:
        json.dump({"history": hist, "standardisation": st, "settings": settings,
                   "scale": scale}, fh)


def _epoch90(curve):
    """First epoch reaching 90 % of the curve's total improvement."""
    c = np.asarray(curve)
    prog = (c[0] - c) / max(c[0] - c.min(), 1e-12)
    return int(np.argmax(prog >= 0.9))


def evaluate_condition(name, root):
    """Scores of one cached condition (None if not fitted)."""
    run = os.path.join(root, name)
    if not os.path.exists(os.path.join(run, "model.weights.h5")):
        return None
    with open(os.path.join(run, "fit.json")) as fh:
        meta = json.load(fh)
    model = load_model(run)
    cfg = synth_cfg(name)
    _, val_ds = _train_val(name, meta.get("scale", 1.0))
    tr = np.load(os.path.join(run, "val_trace.npz"), allow_pickle=True)
    if not np.array_equal(tr["station"], val_ds["station"].values):
        raise ValueError(f"{name}: val_trace does not match the validation split")
    curve = np.sqrt(((tr["mu"][:, :, 1] - val_ds["truth_log10"].values[None, :, 1]) ** 2)
                    .mean(axis=1))
    test = make_synthetic(DEFAULT_SYNTH["n_test"], DEFAULT_SYNTH["seed_test"], cfg)
    sc = cf_helpers.synthetic_scores(predict(model, test, meta["standardisation"]), test)
    best = int(np.argmin([h["val_nll"] for h in meta["history"]]))
    enc = sum(model.get_layer(n).count_params() for n in
              ("token_mlp_1", "token_mlp_2", "block_0", "block_1", "final_ln", "pool"))
    return {"test": {k: np.asarray(v).tolist() for k, v in sc.items()},
            "oracle_syn_rmse_truth": cf_helpers.syn_oracle_rmse(test, cfg),
            "val_syn_rmse_curve": curve.tolist(), "epoch90": _epoch90(curve),
            "val_syn_rmse_min": float(curve.min()), "best_epoch": best,
            "epochs_run": len(meta["history"]), "encoder_params": int(enc)}


def plot_sweep(key, scores, outdir):
    """Curves, error at convergence vs the swept variable, and speed."""
    title, xlab, members = SWEEPS[key]
    members = [(n, x) for n, x in members if scores.get(n)]
    if not members:
        return
    cat = isinstance(members[0][1], str)
    xs = np.arange(len(members)) if cat else np.array([x for _, x in members], float)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, (n, x) in enumerate(members):
        s, col = scores[n], plt.cm.viridis(i / max(len(members) - 1, 1))
        ax[0].plot(s["val_syn_rmse_curve"], color=col, label=f"{x}: 90 % by epoch {s['epoch90']}")
        ax[0].axhline(s["oracle_syn_rmse_truth"], color=col, ls=":", lw=0.8)
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("validation Syn RMSE vs truth (dex)")
    ax[0].set_title("convergence (dotted: each condition's oracle bound)", fontsize=9)
    ax[0].legend(fontsize=7)
    syn = [scores[n]["test"]["rmse_truth"][1] for n, _ in members]
    orc = [scores[n]["oracle_syn_rmse_truth"] for n, _ in members]
    ax[1].plot(xs, syn, "o-", color="C1", label="Syn, test (best epoch)")
    ax[1].plot(xs, orc, "k:", marker="x", label="Syn oracle bound")
    ax[1].plot(xs, [scores[n]["val_syn_rmse_min"] for n, _ in members], "s--", color="C1",
               alpha=0.5, label="Syn, min over epochs (validation)")
    for t, c in ((0, "C0"), (2, "C2")):
        ax[1].plot(xs, [scores[n]["test"]["rmse_truth"][t] for n, _ in members], "o-",
                   color=c, alpha=0.6, label=f"{TAXA[t]}, test")
    ax[1].axhline(1.2 / np.sqrt(12), color="0.6", lw=0.8, ls="--", label="Syn: predict the mean")
    ax[1].set_ylabel("RMSE vs noise-free truth (dex)")
    ax[1].set_title("error at convergence", fontsize=9)
    ax[1].legend(fontsize=7)
    ratio = np.array(syn) / np.array(orc)
    ax[2].plot(xs, [scores[n]["epoch90"] for n, _ in members], "o-", label="epoch to 90 % (Syn)")
    ax[2].plot(xs, [scores[n]["best_epoch"] for n, _ in members], "s--", label="early-stopping epoch")
    ax[2].set_ylabel("epoch")
    a2 = ax[2].twinx()
    a2.plot(xs, ratio, "d-", color="C3", label="Syn error / oracle")
    a2.set_ylabel("Syn error / oracle bound", color="C3")
    ax[2].set_title("speed and distance from the oracle", fontsize=9)
    ax[2].legend(fontsize=7, loc="upper left"), a2.legend(fontsize=7, loc="upper right")
    for a in ax[1:]:
        a.set_xlabel(xlab)
        if cat:
            a.set_xticks(xs, [x for _, x in members], fontsize=8)
        elif key in ("A", "C", "D"):
            a.set_xscale("log"), a.set_xticks(xs, [f"{x:g}" for x in xs])
    fig.suptitle(f"Sweep {key}: Syn feature {title} (8,000 fitted synthetic labels)", fontsize=10)
    fig.savefig(os.path.join(outdir, f"s2_sweep{key}_{title.replace(' ', '_')}.png"),
                dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote sweep", key)


def plot_sweep_repeats(scores, outdir):
    """Sweep C with three seeds per size: every seed as a point, the mean as
    a line, for Syn (plus Pro, Peuk) error at convergence and for speed; the
    left panel shows every seed's validation curve."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    xs, summary = np.array(C_SIZES, float), {}
    for i, dm in enumerate(C_SIZES):
        names = [_seed0_name(dm)] + [f"dmodel_{dm}_s{s}" for s in REPEAT_SEEDS]
        got = [scores[n] for n in names if scores.get(n)]
        if not got:
            continue
        col = plt.cm.viridis(i / 3)
        for j, g in enumerate(got):
            ax[0].plot(g["val_syn_rmse_curve"], color=col, lw=0.8,
                       label=f"d_model {dm}" if j == 0 else None)
        summary[dm] = {k: [g["test"]["rmse_truth"][t] for g in got] for k, t in
                       (("Pro", 0), ("Syn", 1), ("Peuk", 2))}
        summary[dm]["epoch90"] = [g["epoch90"] for g in got]
        summary[dm]["best"] = [g["best_epoch"] for g in got]
    ax[0].axhline(scores["base"]["oracle_syn_rmse_truth"] if scores.get("base") else np.nan,
                  color="k", ls=":", lw=0.8, label="Syn oracle bound")
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("validation Syn RMSE vs truth (dex)")
    ax[0].set_title("convergence, every seed", fontsize=9), ax[0].legend(fontsize=7)
    dms = [dm for dm in C_SIZES if dm in summary]
    for t, c in (("Syn", "C1"), ("Pro", "C0"), ("Peuk", "C2")):
        for dm in dms:
            ax[1].plot([dm] * len(summary[dm][t]), summary[dm][t], "o", color=c, alpha=0.5, ms=4)
        m = [np.mean(summary[dm][t]) for dm in dms]
        sd = [np.std(summary[dm][t]) for dm in dms]
        ax[1].errorbar(dms, m, yerr=sd, color=c, capsize=3,
                       label=f"{t}: mean ± sd over seeds")
    ax[1].set_ylabel("test RMSE vs noise-free truth (dex)")
    ax[1].set_title("error at convergence (dots: seeds)", fontsize=9), ax[1].legend(fontsize=7)
    for k, c, lab in (("epoch90", "C0", "epoch to 90 % (Syn)"), ("best", "C1", "early-stopping epoch")):
        for dm in dms:
            ax[2].plot([dm] * len(summary[dm][k]), summary[dm][k], "o", color=c, alpha=0.5, ms=4)
        ax[2].plot(dms, [np.mean(summary[dm][k]) for dm in dms], "-", color=c, label=lab)
    ax[2].set_ylabel("epoch"), ax[2].set_title("speed (dots: seeds)", fontsize=9)
    ax[2].legend(fontsize=7)
    for a in ax[1:]:
        a.set_xscale("log"), a.set_xticks(xs, [f"{x:g}" for x in xs]), a.set_xlabel("d_model")
    fig.suptitle("Sweep C repeated: encoder width, 3 seeds each (8,000 fitted synthetic labels)",
                 fontsize=10)
    fig.savefig(os.path.join(outdir, "s2_sweepC3_model_size_seeds.png"), dpi=130,
                bbox_inches="tight")
    plt.close(fig)
    print("wrote sweep C3")
    return summary


def plot_examples(key, scores, outdir):
    """Sweeps A, B, D: one test spectrum with each condition's feature, and
    the dip profiles; sweep C: encoder parameter counts."""
    title, _, members = SWEEPS[key]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    if key == "C":
        got = [(n, x) for n, x in members if scores.get(n)]
        ax[0].bar([str(x) for _, x in got], [scores[n]["encoder_params"] for n, _ in got])
        ax[0].set_xlabel("d_model"), ax[0].set_ylabel("encoder parameters")
        ax[0].set_yscale("log"), ax[1].axis("off")
    else:
        wl = master_grid(DEFAULT_SYNTH)
        test = make_synthetic(DEFAULT_SYNTH["n_test"], DEFAULT_SYNTH["seed_test"], DEFAULT_SYNTH)
        u = test["param_d"].values / DEFAULT_SYNTH["d_range"][1]       # same uniform draw
        i = int(np.argmax((test["grid_spacing"].values == 3.5) & (u > 0.8)))
        for j, (n, x) in enumerate(members):
            cfg, col = synth_cfg(n), plt.cm.viridis(j / 3)
            ds = make_synthetic(DEFAULT_SYNTH["n_test"], DEFAULT_SYNTH["seed_test"], cfg)
            row = ds.isel(sample=i)
            p = {k: np.array([row[f"param_{k}"].item()]) for k in ("c", "L", "g", "lambda_g", "d")}
            ok = np.isfinite(row.rrs.values)
            lab = f"{x} %" if key == "D" else (f"σ {x} nm" if key == "A" else str(x))
            ax[0].plot(wl, 1e3 * spectrum_model(wl, p, cfg)[0], color=col, lw=1,
                       label=f"{lab} (d = {p['d'][0]:.2f})")
            ax[0].plot(ds.wavelength.values[ok], 1e3 * row.rrs.values[ok], ".", ms=3, color=col)
            ax[1].plot(wl, dip_profile(wl, cfg), color=col, label=lab)
        ax[0].set_ylabel("Rrs (10⁻³ sr⁻¹)"), ax[1].set_ylabel("dip profile G(λ)")
        ax[0].set_title(f"test spectrum {i} (3.5 nm grid): line noise-free, dots noisy", fontsize=9)
        for a in ax:
            a.set_xlim(470, 630), a.set_xlabel("wavelength (nm)"), a.legend(fontsize=7)
    fig.suptitle(f"Sweep {key} ({title}): examples", fontsize=10)
    fig.savefig(os.path.join(outdir, f"s2_sweep{key}_examples.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", nargs="+", choices=list(SWEEPS), default=["A", "B", "C", "D"])
    ap.add_argument("--only", nargs="+", choices=list(CONDITIONS), default=None)
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply N (smoke tests)")
    ap.add_argument("--epochs", type=int, default=None, help="max epochs (smoke tests)")
    args = ap.parse_args()
    outdir = args.outdir or os.path.join(derived_root(DEFAULT_PIPELINE), "reports", "stage2")
    root = os.path.join(outdir, "feature_sweeps")
    os.makedirs(root, exist_ok=True)
    names = args.only or list(dict.fromkeys(n for k in args.sweep for n, _ in SWEEPS[k][2]))
    if not args.evaluate_only:
        for n in names:
            run_condition(n, root, args.scale, args.epochs)
            gc.collect()
    scores = {n: evaluate_condition(n, root) for n in CONDITIONS}
    with open(os.path.join(outdir, "s2_feature_sweeps_scores.json"), "w") as fh:
        json.dump(scores, fh, indent=1)
    for k in args.sweep:
        if k == "C3":
            summary = plot_sweep_repeats(scores, outdir)
            with open(os.path.join(outdir, "s2_sweepC3_summary.json"), "w") as fh:
                json.dump({str(dm): v for dm, v in summary.items()}, fh, indent=1)
            continue
        plot_sweep(k, scores, outdir)
        plot_examples(k, scores, outdir)


if __name__ == "__main__":
    main()
