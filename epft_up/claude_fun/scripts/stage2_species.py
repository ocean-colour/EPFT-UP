"""Exploratory three-species degeneracy experiment (Billy, after Stage 2).

Species (see synthetic_species.py): A Voigt absorption line (curve-of-growth
degeneracy between column and width), B windowed sinusoid (period encodes the
abundance), C nutrient-ratio pair (cubic of log ratio). Three fits, each with
Stage 2's final setup (10,000 training spectra, 8,000 fitted, 2,000 for early
stopping):
    separate        species in different regions, corr_mode shared
    blended         species overlapping near 560 nm, corr_mode shared
    blended_input   blended, corr_mode input (per-spectrum correlation)
Scored on 500 test spectra per layout against the noise-free truth; species A
also against its exact grid posterior (the degeneracy-aware oracle) on the
first 200 test spectra.

Usage:
    python -m epft_up.claude_fun.scripts.stage2_species [--only NAME ...]
        [--evaluate-only] [--outdir DIR] [--scale 0.02 --epochs 3]
Fits are cached in <outdir>/species/<name>/.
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
from scipy.special import voigt_profile  # noqa: E402

from epft_up.claude_fun.algorithm import (DEFAULT_MODEL, build_model, load_model,  # noqa: E402
                                          predict, save_model)
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root  # noqa: E402
from epft_up.claude_fun.synthetic import DEFAULT_SYNTH, master_grid  # noqa: E402
from epft_up.claude_fun.synthetic_species import (factor_A, factor_B, factor_C,  # noqa: E402
                                                  make_species_synthetic,
                                                  oracle_posterior_A, species_config)

try:
    from epft_up.tests import cf_helpers  # noqa: E402
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
    import cf_helpers  # noqa: E402

CONDITIONS = {"separate": ("separate", "shared"), "blended": ("blended", "shared"),
              "blended_input": ("blended", "input")}
SPECIES = ("A (Voigt line)", "B (sinusoid period)", "C (nutrient ratio)")
N_ORACLE = 200


def _train_val(layout, scale):
    n = max(int(round(DEFAULT_SYNTH["n_train"] * scale)), 80)
    train = make_species_synthetic(n, DEFAULT_SYNTH["seed_train"], species_config(layout))
    return cf_helpers.split_train_val(train, cf_helpers.DEFAULT_FIT["val_frac"])


def run_condition(name, root, scale=1.0, epochs=None):
    run = os.path.join(root, name)
    if os.path.exists(os.path.join(run, "model.weights.h5")):
        print(f"{name}: cached, skipping fit")
        return
    layout, mode = CONDITIONS[name]
    fit_ds, val_ds = _train_val(layout, scale)
    st = cf_helpers.fit_standardisation(fit_ds)
    settings = dict(cf_helpers.DEFAULT_FIT, **({"epochs": epochs} if epochs else {}))
    print(f"{name}: {fit_ds.sizes['sample']} fitted, corr_mode {mode}", flush=True)
    model = build_model(dict(DEFAULT_MODEL, corr_mode=mode))
    hist = cf_helpers.fit(model, fit_ds, st, settings, val_ds=val_ds, verbose=True)
    save_model(model, run)
    with open(os.path.join(run, "fit.json"), "w") as fh:
        json.dump({"history": hist, "standardisation": st, "settings": settings}, fh)


def tau_peak(ds):
    """Peak optical depth of species A per sample."""
    return (10.0 ** ds["sp_A_logW"].values
            * voigt_profile(0.0, ds["sp_A_b"].values, ds["sp_A_gamma"].values))


def evaluate(name, root):
    run = os.path.join(root, name)
    if not os.path.exists(os.path.join(run, "model.weights.h5")):
        return None
    layout, _ = CONDITIONS[name]
    cfg = species_config(layout)
    with open(os.path.join(run, "fit.json")) as fh:
        meta = json.load(fh)
    model = load_model(run)
    test = make_species_synthetic(DEFAULT_SYNTH["n_test"], DEFAULT_SYNTH["seed_test"], cfg)
    pred = predict(model, test, meta["standardisation"])
    sc = cf_helpers.synthetic_scores(pred, test)
    idx = np.arange(min(N_ORACLE, test.sizes["sample"]))
    orc = oracle_posterior_A(test, cfg, idx)
    sd_tot = pred["sigma"].values[idx, 0]
    return {"scores": {k: np.asarray(v).tolist() for k, v in sc.items()},
            "best_epoch": int(np.argmin([h["val_nll"] for h in meta["history"]])),
            "truth": test["truth_log10"].values.tolist(),
            "mean": pred["mean"].values.tolist(), "sigma": pred["sigma"].values.tolist(),
            "corr_AB": pred["corr"].values[:, 0, 1].tolist(),
            "corr_AC": pred["corr"].values[:, 0, 2].tolist(),
            "tau_peak": tau_peak(test).tolist(),
            "oracle_A_mean": orc["mean"].tolist(), "oracle_A_sd": orc["sd"].tolist(),
            # Model's uncertainty about the noise-free A: total minus label noise.
            "model_A_signal_sd": np.sqrt(np.maximum(sd_tot ** 2 - 0.15 ** 2, 0.0)).tolist()}


def plot_examples(outdir):
    """One spectrum per layout with each species factor; parameter examples;
    the curve of growth of species A."""
    wl = master_grid(DEFAULT_SYNTH)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.subplots_adjust(hspace=0.35)
    for r, layout in enumerate(("separate", "blended")):
        cfg = species_config(layout)
        ds = make_species_synthetic(50, DEFAULT_SYNTH["seed_test"], cfg)
        i = int(np.argmax(ds["grid_spacing"].values == 2.0))
        sp = {k.replace("sp_", ""): ds[k].values[i:i + 1] for k in ds if str(k).startswith("sp_")}
        a = ax[r, 0]
        for f, lab in ((factor_A(wl, sp)[0], "A"), (factor_B(wl, sp, cfg)[0], "B"),
                       (factor_C(wl, sp, cfg)[0], "C")):
            a.plot(wl, f, label=f"factor {lab}")
        a.set_title(f"{layout}: species factors (spectrum {i})", fontsize=9)
        a.legend(fontsize=7), a.set_xlabel("wavelength (nm)")
        a = ax[r, 1]
        ok = np.isfinite(ds["rrs"].values[i])
        a.plot(wl[ok], 1e3 * ds["rrs_clean"].values[i][ok], "k-", lw=1, label="noise-free")
        a.plot(wl[ok], 1e3 * ds["rrs"].values[i][ok], ".", ms=3, label="noisy bands")
        a.set_title(f"{layout}: spectrum; labels A, B, C = "
                    + ", ".join(f"{v:.2f}" for v in ds["truth_log10"].values[i]), fontsize=9)
        a.set_ylabel("Rrs (10⁻³ sr⁻¹)"), a.legend(fontsize=7), a.set_xlabel("wavelength (nm)")
    cfg = species_config("separate")
    a = ax[0, 2]
    for lw_ in (-0.3, 0.5, 1.2, 1.8):
        for b in (3.0, 8.0):
            s = {"A_logW": np.array([lw_]), "A_b": np.array([b]), "A_gamma": np.array([0.1 * b]),
                 "A_center": np.array([575.0])}
            a.plot(wl, factor_A(wl, s)[0], ls="-" if b == 3 else "--",
                   label=f"log W {lw_}, b {b:g}")
    a.set_xlim(540, 610), a.set_title("species A line profiles (solid b = 3, dashed b = 8 nm)",
                                      fontsize=9)
    a.legend(fontsize=6, ncol=2)
    a = ax[1, 2]
    W = np.logspace(-1, 2.2, 60)
    fine = np.arange(450.0, 700.0, 0.05)
    for b in (3.0, 5.0, 8.0):
        s = lambda w: {"A_logW": np.array([np.log10(w)]), "A_b": np.array([b]),  # noqa: E731
                       "A_gamma": np.array([0.1 * b]), "A_center": np.array([575.0])}
        ew = [np.trapezoid(1 - factor_A(fine, s(w))[0], fine) for w in W]
        a.loglog(W, ew, label=f"b = {b:g} nm")
    a.loglog(W, W, "k:", lw=0.8, label="linear: EW = W")
    a.axvspan(10 ** cfg["A_logW_range"][0], 10 ** cfg["A_logW_range"][1], color="0.92", zorder=0)
    a.set_xlabel("W (nm), label A = 3 + log10 W"), a.set_ylabel("equivalent width (nm)")
    a.set_title("curve of growth (grey: label range); saturation makes W and b degenerate",
                fontsize=9)
    a.legend(fontsize=7)
    fig.savefig(os.path.join(outdir, "s2_species_examples.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_results(res, outdir):
    names = [n for n in CONDITIONS if res.get(n)]
    fig, ax = plt.subplots(len(names), 3, figsize=(14, 4.2 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        t, m, s = (np.array(res[n][k]) for k in ("truth", "mean", "sigma"))
        sc = res[n]["scores"]
        for k in range(3):
            a = ax[r, k]
            a.errorbar(t[:, k], m[:, k], yerr=s[:, k], fmt=".", ms=3, elinewidth=0.3, alpha=0.6)
            lim = [t[:, k].min() - 0.1, t[:, k].max() + 0.1]
            a.plot(lim, lim, "k-", lw=0.7)
            a.set_title(f"{n}: {SPECIES[k]}\nRMSE vs truth {sc['rmse_truth'][k]:.3f}; "
                        f"68 % coverage {sc['cov68'][k]:.0%}", fontsize=8.5)
            a.set_xlabel("noise-free label"), a.set_ylabel("predicted mean ± σ")
    fig.savefig(os.path.join(outdir, "s2_species_results.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_degeneracy(res, outdir):
    """Species A: model uncertainty vs the exact posterior, errors vs
    saturation; learned A-C and A-B correlations (input mode)."""
    names = [n for n in CONDITIONS if res.get(n)]
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    fig.subplots_adjust(wspace=0.45)
    mx = 0.0
    for j, n in enumerate(names):
        r = res[n]
        k = len(r["oracle_A_sd"])
        tau = np.array(r["tau_peak"][:k])
        o_sd, m_sd = np.array(r["oracle_A_sd"]), np.array(r["model_A_signal_sd"])
        mx = max(mx, o_sd.max(), m_sd.max())
        t = np.array(r["truth"])[:k, 0]
        m_err = np.abs(np.array(r["mean"])[:k, 0] - t)
        o_err = np.abs(np.array(r["oracle_A_mean"]) - t)
        sc = ax[0].scatter(o_sd, m_sd, c=np.log10(tau), s=8, cmap="viridis",
                           marker="os^"[j], label=n, vmin=-1.6, vmax=0.6)
        order = np.argsort(tau)
        sm = lambda v: np.convolve(v[order], np.ones(25) / 25, mode="valid")  # noqa: E731
        ax[1].plot(sm(tau), np.sqrt(sm(m_err ** 2)), color=f"C{j}", label=f"{n}: model")
        ax[1].plot(sm(tau), np.sqrt(sm(o_err ** 2)), color=f"C{j}", ls=":", label=f"{n}: oracle")
    ax[0].plot([0, mx], [0, mx], "k-", lw=0.7, label="1:1")
    ax[0].set_xlabel("exact posterior sd of A (dex)")
    ax[0].set_ylabel("model sd of A, label noise removed (dex)")
    ax[0].set_title("species A: model uncertainty vs exact posterior\n(colour: log10 peak τ)",
                    fontsize=9)
    ax[0].legend(fontsize=7)
    fig.colorbar(sc, ax=ax[0], label="log10 peak optical depth", pad=0.02, fraction=0.05)
    ax[1].set_xscale("log"), ax[1].set_xlabel("peak optical depth τ (running mean of 25)")
    ax[1].set_ylabel("A RMSE vs truth (dex)")
    ax[1].set_title("species A error vs saturation", fontsize=9), ax[1].legend(fontsize=6)
    for a, key, lab in ((ax[2], "corr_AC", "corr(A, C)"), (ax[3], "corr_AB", "corr(A, B)")):
        for j, n in enumerate(names):
            a.hist(res[n][key], np.linspace(-1, 1, 41), histtype="step", color=f"C{j}",
                   label=n, density=True)
        a.set_xlabel(f"predicted {lab} of the total covariance"), a.legend(fontsize=7)
        a.set_title(f"{lab} per test spectrum (shared mode: one R for all)", fontsize=9)
    fig.savefig(os.path.join(outdir, "s2_species_degeneracy.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    outdir = args.outdir or os.path.join(derived_root(DEFAULT_PIPELINE), "reports", "stage2")
    root = os.path.join(outdir, "species")
    os.makedirs(root, exist_ok=True)
    if not args.evaluate_only:
        for n in args.only:
            run_condition(n, root, args.scale, args.epochs)
            gc.collect()
    res = {n: evaluate(n, root) for n in CONDITIONS}
    summary = {n: (None if r is None else
                   {"scores": r["scores"], "best_epoch": r["best_epoch"],
                    "A_model_vs_oracle_sd_median": [float(np.median(r["model_A_signal_sd"])),
                                                    float(np.median(r["oracle_A_sd"]))],
                    "A_oracle_rmse": float(np.sqrt(np.mean((np.array(r["oracle_A_mean"])
                                                            - np.array(r["truth"])[:len(r["oracle_A_mean"]), 0]) ** 2))),
                    "corr_AC_median": float(np.median(r["corr_AC"]))})
               for n, r in res.items()}
    with open(os.path.join(outdir, "s2_species_scores.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    plot_examples(outdir)
    if any(res.values()):
        plot_results(res, outdir)
        plot_degeneracy(res, outdir)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
