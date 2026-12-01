"""Stage 4 verification plots (cf_design.md, S4.9).

Usage: python -m epft_up.claude_fun.scripts.stage4_plots --step 1 [--outdir DIR]
Default outdir: <DERIVED_ROOT>/reports/stage4/ (needs $OS_COLOR).
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from epft_up.claude_fun import validation as V  # noqa: E402
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root  # noqa: E402
from epft_up.claude_fun.train import RUNS, load_data  # noqa: E402

# Synthetic calibration cases for step 1: sigma_scale multiplies the true
# spread, so 1.5 = stated sigma too small (overconfident), 0.6 = too large.
CASES = ((1.0, "correctly specified"), (1.5, "reference: σ too small (×1/1.5)"),
         (0.6, "reference: σ too large (×1/0.6)"))
N_SYNTH = 2000


def _save(fig, outdir, name):
    path = os.path.join(outdir, f"{name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# --- step 1 ---------------------------------------------------------------------

def plot_pit_synthetic(outdir, cfg=V.DEFAULT_VALID):
    """PIT histograms of known Gaussian cases with the 95 % binomial band of a
    uniform histogram. The correctly specified case must lie inside the band."""
    bins = cfg["pit_bins"]
    lo, hi = stats.binom.ppf([0.025, 0.975], N_SYNTH, 1 / bins)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (scale, title) in zip(axes, CASES):
        y, mu, s = V.gaussian_test_case(N_SYNTH, seed=10, sigma_scale=scale)
        counts = V.pit_histogram(V.pit_values(y, mu, s), bins)
        ax.bar(np.arange(bins) / bins, counts, width=1 / bins, align="edge", color="C0",
               edgecolor="w")
        ax.axhspan(lo, hi, color="0.8", zorder=0, label="95 % band, uniform")
        ax.axhline(N_SYNTH / bins, color="k", lw=0.8)
        ax.set(title=title, xlabel="PIT = Φ((y − μ)/σ)", xlim=(0, 1))
    axes[0].set_ylabel(f"count (n = {N_SYNTH})")
    axes[0].legend(fontsize=7, loc="lower center")
    fig.suptitle("Step 1 — PIT histograms of synthetic Gaussian predictions")
    fig.tight_layout()
    _save(fig, outdir, "s4_step1_pit_synthetic")


def plot_reliability_synthetic(outdir, cfg=V.DEFAULT_VALID):
    """Empirical vs nominal central-interval coverage for the same cases."""
    lv = np.array(cfg["reliability_levels"])
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for scale, title in CASES:
        y, mu, s = V.gaussian_test_case(N_SYNTH, seed=10, sigma_scale=scale)
        ax.plot(lv, V.reliability_curve(y, mu, s, lv), "o-", ms=3, label=title)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="nominal coverage of central interval", ylabel="empirical coverage",
           xlim=(0, 1), ylim=(0, 1), title="Step 1 — reliability, synthetic")
    ax.legend(fontsize=7)
    _save(fig, outdir, "s4_step1_reliability_synthetic")


def prediction_smoke(outdir, cfg=V.DEFAULT_VALID):
    """Load the main run, predict (cached), check coverage of samples, and
    measure the Monte Carlo noise of T draws by predicting LOSO a second
    time on each loaded model (independent draws). Writes
    s4_step1_predictions_main.json."""
    data = load_data()[0]
    preds = V.run_predictions("main", data, cfg)
    other = V.cv_predictions(V.run_path("main"), data["train"], "loso", dict(cfg, repeats=2))
    base = preds["cv_loso"]
    dmu = np.abs(other["mean"].values - base["mean"].values)
    dsig = np.abs(other["sigma"].values / base["sigma"].values - 1)
    out = {"sets": {k: {"n": int(p.sizes["sample"]),
                        "folds": int(np.unique(p["fold"].values).size) if "fold" in p else 1}
                    for k, p in preds.items()},
           "ctds001_loso_mean": base["mean"].values[0].round(3).tolist(),
           "mc_noise_T": cfg["T"],
           "mc_max_abs_dmu_dex": dmu.max(axis=0).round(4).tolist(),
           "mc_median_abs_dmu_dex": np.median(dmu, axis=0).round(4).tolist(),
           "mc_max_rel_dsigma": dsig.max(axis=0).round(4).tolist()}
    with open(os.path.join(outdir, "s4_step1_predictions_main.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


# --- step 2 ---------------------------------------------------------------------

TAXON_LABELS = {"pro": "Prochlorococcus", "syn": "Synechococcus", "peuk": "picoeukaryotes"}


def _amt24_subsets(ds):
    """All 26 samples and the 21 inside Lange's 30 Sep-1 Nov window."""
    w = np.flatnonzero(ds["in_lange_window"].values.astype(bool))
    return {"all": ds, "lange_window": ds.isel(sample=w)}


def moana_insample_rows(ds, cfg=V.DEFAULT_VALID):
    """Retrained (in-sample) and published MOANA scores on both subsets.
    Outputs: (dict label -> per-taxon metrics, dict label -> fit summary,
    dict label -> (subset ds, retrained points, published points))."""
    rows, fits, points = {}, {}, {}
    for name, sub in _amt24_subsets(ds).items():
        pred, model = V.moana_insample(sub, cfg)
        fit = V.moana_fit_summary(model)
        tab = V.score_table(pred, sub, cfg)
        tab["r2_adj"] = [V.adjusted_r2(tab.loc[t, "r2"], tab.loc[t, "n"], fit[t]["k"])
                         for t in tab.index]
        rows[f"retrained_{name}"] = tab.to_dict("index")
        pub = V.moana_published(sub)
        rows[f"published_{name}"] = V.score_table(pub, sub, cfg).to_dict("index")
        fits[name] = fit
        points[name] = (sub, pred["point"].values, pub["point"].values)
    return rows, fits, points


LANGE_STYLE = (("Lange T1 full fit (n = 73/78)", "full_fit", dict(marker="s", color="k")),
               ("Lange T2 bootstrap CV (n = 16)", "cv_bootstrap", dict(marker="s", mfc="none", color="k")),
               ("Lange CTD-only full fit (Syn)", "ctd_only_full_fit", dict(marker="X", color="k")))
OURS_STYLE = (("retrained, in-sample, all 26", "retrained_all", dict(marker="o", color="C0")),
              ("retrained, in-sample, Lange window (21)", "retrained_lange_window",
               dict(marker="o", color="C2")),
              ("published, our 26 matchups", "published_all", dict(marker="^", color="C3")),
              ("published, Lange window (21)", "published_lange_window",
               dict(marker="^", color="C1")))
YLIM = {"bias": (0.4, 1.6), "mae": (1.0, 2.0), "r2": (-0.6, 1.0)}


def _clip_point(ax, x, y, metric, style):
    """Plot y at x; values outside YLIM are drawn at the edge and labelled."""
    lo, hi = YLIM[metric]
    yc = min(max(y, lo), hi)
    ax.plot(x, yc, ls="none", ms=7, **style)
    if yc != y:
        ax.annotate(f"{y:.2f}", (x, yc), xytext=(4, -10 if yc == hi else 4), textcoords="offset points",
                    fontsize=6, color=style["color"])


def plot_moana_vs_lange(outdir, rows, lange):
    """Bias, MAE, R2 per taxon: Lange's published rows against our retrained
    (in-sample) and published MOANA. Adjusted R2 of the retrained fits as
    open circles on the R2 panel."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    hyper = lange[lange["resolution"] == "hyper"]
    for ax, metric in zip(axes, ("bias", "mae", "r2")):
        for j, t in enumerate(TAXON_LABELS):
            for i, (lab, arr, st) in enumerate(LANGE_STYLE):
                r = hyper[(hyper["arrangement"] == arr) & (hyper["taxon"] == t)
                          & (hyper["source"] != "table1")]
                if len(r) and np.isfinite(r[metric].iloc[0]):
                    _clip_point(ax, j - 0.3 + 0.08 * i, r[metric].iloc[0], metric, st)
            for i, (lab, key, st) in enumerate(OURS_STYLE):
                x = j + 0.08 * i
                _clip_point(ax, x, rows[key][t][metric], metric, st)
                if metric == "r2" and key.startswith("retrained"):
                    _clip_point(ax, x, rows[key][t]["r2_adj"], metric, dict(st, mfc="none"))
        ax.set_xticks(range(3), list(TAXON_LABELS.values()), fontsize=8)
        ax.set_ylim(*YLIM[metric])
        ax.axhline(1.0 if metric != "r2" else 0.0, color="0.7", lw=0.8)
        ax.set_title({"bias": "bias (×, 10^mean Δlog10)", "mae": "MAE (×, 10^mean |Δlog10|)",
                      "r2": "R² (Pro linear; open: adjusted, Eq. 10)"}[metric], fontsize=9)
    handles = [plt.Line2D([], [], ls="none", ms=7, **st) for _, _, st in LANGE_STYLE + OURS_STYLE]
    fig.legend(handles, [s[0] for s in LANGE_STYLE + OURS_STYLE], loc="lower center", ncol=4,
               fontsize=7, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Step 2 — MOANA on AMT24 (hyperspectral, in situ): ours vs Lange et al. 2020")
    fig.tight_layout()
    _save(fig, outdir, "s4_step2_moana_vs_lange")


def plot_moana_insample_scatter(outdir, points):
    """Predicted vs observed, retrained in-sample (all 26) and published;
    censored Pro (observed 0) and non-positive predictions left out;
    predictions beyond the axes drawn at the edge."""
    sub, ret, pub = points["all"]
    obs, win = sub["abundance"].values, sub["in_lange_window"].values.astype(bool)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, (t, name) in enumerate(TAXON_LABELS.items()):
        ax, o = axes[k], obs[:, k]
        lo, hi = np.nanmin(o[o > 0]) / 3, np.nanmax(o) * 3
        for pts, lab, mk in ((ret[:, k], "retrained, in-sample", "o"), (pub[:, k], "published", "^")):
            ok = (o > 0) & (pts > 0)
            for sel, col in ((ok & win, "C0" if mk == "o" else "C3"), (ok & ~win, "0.5")):
                ax.scatter(o[sel], np.clip(pts[sel], lo, hi), marker=mk, s=22, color=col,
                           facecolors=col if mk == "o" else "none")
        ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=name,
               xlabel="observed (cells mL⁻¹)")
    axes[0].set_ylabel("MOANA predicted (cells mL⁻¹)")
    handles = [plt.Line2D([], [], ls="none", marker="o", color="C0"),
               plt.Line2D([], [], ls="none", marker="^", mfc="none", color="C3"),
               plt.Line2D([], [], ls="none", marker="o", color="0.5")]
    axes[0].legend(handles, ["retrained, in-sample", "published", "grey: before Lange window"],
                   fontsize=7)
    fig.suptitle("Step 2 — MOANA on AMT24, in-sample (points beyond the axes drawn at the edge)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step2_moana_insample_scatter")


def step2(outdir):
    ds = load_data()[0]["train"]
    rows, fits, points = moana_insample_rows(ds)
    plot_moana_vs_lange(outdir, rows, V.lange_tables())
    plot_moana_insample_scatter(outdir, points)
    out = {"metrics": rows, "retrained_fits": fits}
    with open(os.path.join(outdir, "s4_step2_moana_insample.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for key, tab in rows.items():
        print(key, {t: {m: round(float(v), 3) for m, v in r.items()} for t, r in tab.items()})
    print(json.dumps(fits))


# --- step 3 ---------------------------------------------------------------------

SCHEMES = ("loso", "lat")
BASELINES = ("climatology", "climatology_observed", "moana_retrained")


def _model_colours(names):
    """Fixed colours: main C0, baselines grey/black, ablations C1..."""
    fixed = {"main": "C0", "climatology": "0.6", "climatology_observed": "0.3",
             "moana_retrained": "k"}
    abl = [n for n in names if n not in fixed]
    return {**fixed, **{n: f"C{i + 1}" for i, n in enumerate(abl)}}


def _probabilistic(preds):
    return [m for m, p in preds.items() if "sigma" in p]


def plot_metrics_overview(outdir, tab, scheme, lange):
    """MAE, NLL and 68/95 % coverage per taxon for every model; Lange's
    hyperspectral full-fit (in-sample) and bootstrap-CV MAE as references."""
    models = list(dict.fromkeys(tab["model"]))
    col = _model_colours(models)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    per = tab[tab["taxon"] != "joint"]
    for ax, metric in zip(axes, ("mae", "nll", "cov68", "cov95")):
        for i, m in enumerate(models):
            r = per[per["model"] == m].set_index("taxon")
            x = np.arange(3) - 0.3 + 0.6 * i / max(len(models) - 1, 1)
            y = np.array([r.loc[t, metric] if metric in r else np.nan for t in TAXON_LABELS], float)
            cap = 3.0 if metric == "mae" else np.inf
            ax.plot(x, np.minimum(y, cap), "o", color=col[m], ms=6, label=m)
            for xi, yi in zip(x, y):
                if yi > cap:
                    ax.annotate(f"{yi:.1f}", (xi, cap), xytext=(3, -9), textcoords="offset points",
                                fontsize=6, color=col[m])
        if metric == "mae":
            for arr, mk in (("full_fit", "s"), ("cv_bootstrap", "D")):
                ref = lange[(lange["source"] == "table2") & (lange["resolution"] == "hyper")
                            & (lange["arrangement"] == arr)].set_index("taxon")
                ax.plot(np.arange(3) + 0.38, [ref.loc[t, "mae"] for t in TAXON_LABELS], mk,
                        mfc="none", color="k", ms=7,
                        label=f"Lange {'T1 in-sample' if arr == 'full_fit' else 'T2 bootstrap CV'}")
            ax.set_ylim(1.0, 3.0)
        if metric.startswith("cov"):
            nominal = 0.68 if metric == "cov68" else 0.95
            band = stats.binom.ppf([0.025, 0.975], 24, nominal) / 24
            ax.axhspan(*band, color="0.9", zorder=0)
            ax.axhline(nominal, color="k", lw=0.8)
            ax.set_ylim(0.3, 1.02)
        ax.set_xticks(range(3), list(TAXON_LABELS.values()), fontsize=8)
        ax.set_title({"mae": "MAE (×; clipped at 3)", "nll": "NLL, observed labels",
                      "cov68": "68 % coverage (grey: binomial 95 %, n = 24)",
                      "cov95": "95 % coverage"}[metric], fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=7, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"Step 3 — AMT24 cross-validation ({scheme}), identical folds for all models")
    fig.tight_layout()
    _save(fig, outdir, f"s4_step3_metrics_{scheme}")


def plot_pred_vs_obs(outdir, preds, ds, scheme):
    """Main run held-out mean ± 1 sigma_total against observed; censored Pro
    as downward triangles at the detection limit; retrained MOANA as open
    grey circles (within the axes)."""
    lab, p = V.observed_log10(ds), preds["main"]
    moana = np.log10(np.clip(V.point_prediction(preds["moana_retrained"]), 1e-300, None))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for k, (t, name) in enumerate(TAXON_LABELS.items()):
        ax, o, c = axes[k], lab["obs"][:, k], lab["cen"][:, k]
        mu, sd = p["mean"].values[:, k], p["sigma"].values[:, k]
        lo, hi = np.nanmin(lab["y"][o, k]) - 0.5, np.nanmax(lab["y"][o, k]) + 0.5
        ylo = min(lo, np.nanmin(mu - sd) if c.any() else lo)
        ax.errorbar(lab["y"][o, k], mu[o], yerr=sd[o], fmt="o", ms=4, color="C0", lw=0.8,
                    label="Claude Fun (main) ± 1σ")
        if c.any():   # true value below the DL (log10 ~0.1), far left of the axis
            xc = lo + 0.08 * (hi - lo) * np.arange(1, c.sum() + 1) / c.sum()
            ax.errorbar(xc, mu[c], yerr=sd[c], fmt="v", ms=6, color="C3", lw=0.8,
                        label=f"censored, < DL ({lab['log_dl'][c, k].max():.2f}); x arbitrary")
        ax.plot(lab["y"][o, k], np.clip(moana[o, k], ylo, hi), "o", mfc="none", color="0.5", ms=5,
                label="MOANA retrained")
        ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
        ax.set(xlim=(lo, hi), ylim=(ylo, hi), title=name, xlabel="observed log10(cells mL⁻¹)")
    axes[0].set_ylabel("held-out prediction, log10(cells mL⁻¹)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Step 3 — held-out predictions ({scheme}); MOANA outside the axes drawn at the edge")
    fig.tight_layout()
    _save(fig, outdir, f"s4_step3_pred_vs_obs_{scheme}")


def plot_pit(outdir, preds, ds, scheme, cfg=V.DEFAULT_VALID):
    """PIT histograms (observed labels, scoring sigma) per probabilistic
    model (rows) and taxon (columns), with the binomial 95 % band."""
    models, lab = _probabilistic(preds), V.observed_log10(ds)
    bins = cfg["pit_bins_cv"]
    fig, axes = plt.subplots(len(models), 3, figsize=(10, 1.9 * len(models)), squeeze=False,
                             sharex=True)
    for i, m in enumerate(models):
        sig = V.scoring_sigma(preds[m], lab, cfg)
        for k, name in enumerate(TAXON_LABELS.values()):
            o, ax = lab["obs"][:, k], axes[i, k]
            pit = V.pit_values(lab["y"][o, k], preds[m]["mean"].values[o, k], sig[o, k])
            ax.bar(np.arange(bins) / bins, V.pit_histogram(pit, bins), width=1 / bins,
                   align="edge", edgecolor="w", color=_model_colours(models)[m])
            ax.axhspan(*stats.binom.ppf([0.025, 0.975], o.sum(), 1 / bins), color="0.85", zorder=0)
            ax.set_xlim(0, 1)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if k == 0:
                ax.set_ylabel(m, fontsize=7)
    fig.suptitle(f"Step 3 — PIT, observed labels ({scheme}; grey: binomial 95 % for uniform)")
    fig.tight_layout()
    _save(fig, outdir, f"s4_step3_pit_{scheme}")


def plot_reliability(outdir, preds, ds, scheme, cfg=V.DEFAULT_VALID):
    """Empirical vs nominal central-interval coverage per taxon."""
    models, lab = _probabilistic(preds), V.observed_log10(ds)
    lv, col = np.array(cfg["reliability_levels"]), _model_colours(models)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for k, (ax, name) in enumerate(zip(axes, TAXON_LABELS.values())):
        o = lab["obs"][:, k]
        for m in models:
            sig = V.scoring_sigma(preds[m], lab, cfg)
            ax.plot(lv, V.reliability_curve(lab["y"][o, k], preds[m]["mean"].values[o, k],
                                            sig[o, k], lv), "o-", ms=3, color=col[m], label=m)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f"{name} (n = {o.sum()})",
               xlabel="nominal coverage")
    axes[0].set_ylabel("empirical coverage")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Step 3 — reliability ({scheme})")
    fig.tight_layout()
    _save(fig, outdir, f"s4_step3_reliability_{scheme}")


def plot_joint_coverage(outdir, tab, scheme):
    """68 and 95 % joint-ellipsoid coverage per probabilistic model, with the
    binomial 95 % range of a calibrated model at this n."""
    j = tab[tab["taxon"] == "joint"].set_index("model")
    n = int(j["n"].iloc[0])
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(j), 3.8))
    for off, lvl, mk in ((-0.15, 0.68, "o"), (0.15, 0.95, "s")):
        band = stats.binom.ppf([0.025, 0.975], n, lvl) / n
        ax.fill_between([-0.5, len(j) - 0.5], *band, color="0.9" if lvl == 0.68 else "0.8",
                        alpha=0.6, zorder=0)
        ax.axhline(lvl, color="k", lw=0.8)
        ax.plot(np.arange(len(j)) + off, j[f"cov{round(lvl * 100)}_joint"], mk, ms=7,
                label=f"{round(lvl * 100)} % ellipsoid")
    ax.set_xticks(range(len(j)), j.index, rotation=30, ha="right", fontsize=8)
    ax.set(ylim=(0.3, 1.02), ylabel="empirical coverage",
           title=f"Step 3 — joint ellipsoid coverage ({scheme}, n = {n})")
    ax.legend(fontsize=7)
    _save(fig, outdir, f"s4_step3_joint_coverage_{scheme}")


def plot_paired(outdir, paired, scheme):
    """Per-sample score difference vs main (mean ± 2 SE) for every other
    probabilistic model: below zero = better than main."""
    scores = list(dict.fromkeys(paired["score"]))
    models = list(dict.fromkeys(paired["model"]))
    col = _model_colours(["main"] + models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [7, 3]})
    for ax, sel in zip(axes, ([s for s in scores if s.startswith("nll") or s == "joint_nll"],
                              [s for s in scores if s.startswith("crps")])):
        for i, m in enumerate(models):
            r = paired[paired["model"] == m].set_index("score").loc[sel]
            x = np.arange(len(sel)) - 0.35 + 0.7 * i / max(len(models) - 1, 1)
            ax.errorbar(x, r["diff"], yerr=2 * r["se"], fmt="o", ms=4, capsize=2, color=col[m], label=m)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(sel)), sel, fontsize=8)
        ax.set_ylim(-1.5, 2.5) if ax is axes[0] else None
    axes[0].set_title("Δ NLL vs main (± 2 SE over samples; clipped at 2.5)", fontsize=9)
    axes[1].set_title("Δ CRPS vs main (dex)", fontsize=9)
    axes[0].legend(fontsize=6, ncol=3)
    fig.suptitle(f"Step 3 — paired comparison with main ({scheme}); below 0 = better than main")
    fig.tight_layout()
    _save(fig, outdir, f"s4_step3_paired_vs_main_{scheme}")


def plot_sst_importance(outdir, imp):
    """Delta NLL and delta MAE (permuted minus intact) per taxon, mean ± sd
    over permutations, per run and scheme."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    keys = list(imp)
    for i, key in enumerate(keys):
        x = np.arange(3) - 0.25 + 0.5 * i / max(len(keys) - 1, 1)
        for ax, m in zip(axes, ("dnll", "dmae")):
            ax.errorbar(x, imp[key][f"{m}_mean"], yerr=imp[key][f"{m}_sd"], fmt="o", ms=5,
                        capsize=3, label=key)
    for ax, t in zip(axes, ("ΔNLL (permuted − intact)", "ΔMAE (×, permuted − intact)")):
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(3), list(TAXON_LABELS.values()), fontsize=8)
        ax.set_title(t, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle("Step 3 — SST permutation importance (held-out samples, "
                 f"{V.DEFAULT_VALID['n_perm']} permutations)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step3_sst_permutation")


def step3(outdir, cfg=V.DEFAULT_VALID):
    data = load_data()[0]
    ds, lange, tables, imp = data["train"], V.lange_tables(), [], {}
    for scheme in SCHEMES:
        preds = V.cv_model_predictions(data, scheme, list(RUNS), cfg)
        tab = V.long_table(preds, ds, scheme, cfg)
        tables.append(tab)
        plot_metrics_overview(outdir, tab, scheme, lange)
        plot_pred_vs_obs(outdir, preds, ds, scheme)
        plot_pit(outdir, preds, ds, scheme, cfg)
        plot_reliability(outdir, preds, ds, scheme, cfg)
        plot_joint_coverage(outdir, tab, scheme)
        paired = V.paired_differences(preds, "main", ds, cfg)
        paired.assign(scheme=scheme).to_csv(os.path.join(outdir, f"s4_step3_paired_vs_main_{scheme}.csv"),
                                            index=False)
        plot_paired(outdir, paired, scheme)
        perms = V.sst_permutations(ds.sizes["sample"], cfg)
        for run in [r for r in ("main", "abl_sst_off") if r in preds]:
            permuted = V.permuted_predictions(V.run_path(run), ds, scheme, perms, cfg)
            imp[f"{run} {scheme}"] = V.sst_importance(preds[run], permuted, ds, cfg)
    plot_sst_importance(outdir, imp)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(os.path.join(outdir, "s4_step3_metrics.csv"), index=False)
    with open(os.path.join(outdir, "s4_step3_sst_permutation.json"), "w") as fh:
        json.dump({k: v.to_dict("index") for k, v in imp.items()}, fh, indent=1, default=float)
    print("runs found:", sorted(set(out["model"]) - set(BASELINES)))


# --- step 4 ---------------------------------------------------------------------

GRID_LABELS = {"moana": "(a) MOANA 414–660 @ 2 nm", "oci": "(b) OCI-like 5 nm FWHM @ 2.5 nm",
               "multi": "(c) multispectral, 6 bands"}


def plot_degraded_spectra(outdir, ds, cfg=V.DEFAULT_VALID, stations=("CTDS001", "CTDS026")):
    """Native spectrum ± sigma and its three degraded versions, for two
    contrasting stations (sanity check of the degradation)."""
    names = ds["station"].values.astype(str)
    fig, axes = plt.subplots(1, len(stations), figsize=(12, 4))
    for ax, st in zip(axes, stations):
        i = int(np.flatnonzero(names == st)[0])
        wl, r, s = ds["wavelength"].values, ds["rrs"].values[i], ds["sigma_rrs"].values[i]
        m = (wl >= 395) & (wl <= 705)
        ax.fill_between(wl[m], (r - s)[m], (r + s)[m], color="0.85", label="native ± σ")
        ax.plot(wl[m], r[m], "k-", lw=1, label="native 3.5 nm")
        for k, (g, spec) in enumerate(cfg["grids"].items()):
            c, rn, sn = V.degrade_spectrum(wl, r, s, spec)
            ax.errorbar(c, rn, yerr=sn, fmt="o-" if g == "multi" else ".", ms=3, lw=0.6,
                        color=f"C{k}", label=GRID_LABELS[g], alpha=0.8)
        ax.set(title=f"{st} ({float(ds['lat'].values[i]):.1f}°)", xlabel="wavelength (nm)")
    axes[0].set_ylabel("Rrs (sr⁻¹)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Step 4 — degraded inputs (σ propagated, then floored)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step4_degraded_spectra")


def plot_robustness(outdir, native, degs, cfg=V.DEFAULT_VALID):
    """|dmu|/sigma_total per held-out sample (main, LOSO) by grid and taxon,
    with the median and the 0.25 criterion line."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, TAXON_LABELS.values())):
        for j, (g, deg) in enumerate(degs.items()):
            r = np.maximum(V.robustness_ratio(native, deg)[:, k], 1e-3)
            x = j + np.random.default_rng(j).uniform(-0.12, 0.12, r.size)
            ax.plot(x, r, "o", ms=3.5, color=f"C{j}", alpha=0.7)
            ax.plot([j - 0.25, j + 0.25], [np.median(r)] * 2, "k-", lw=2)
        ax.axhline(cfg["robust_threshold"], color="C3", ls="--", lw=1, label="0.25 criterion (a, b)")
        ax.set_xticks(range(len(degs)), [GRID_LABELS[g].split(" ", 1)[0] + " " + g for g in degs],
                      fontsize=8)
        ax.set(yscale="log", title=name)
    axes[0].set_ylabel("|μ_degraded − μ_native| / σ_total (black: median)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Step 4 — resolution robustness, main run, LOSO held-out predictions (n = 26)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step4_robustness")


def plot_robustness_runs(outdir, summary, cfg=V.DEFAULT_VALID):
    """Median ratio per run, grid and taxon."""
    runs = list(dict.fromkeys(summary["run"]))
    col = _model_colours(runs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, g in zip(axes, cfg["grids"]):
        for i, run in enumerate(runs):
            r = summary[(summary["run"] == run) & (summary["grid"] == g)].set_index("taxon")
            x = np.arange(3) - 0.3 + 0.6 * i / max(len(runs) - 1, 1)
            ax.plot(x, [r.loc[t, "median"] for t in TAXON_LABELS], "o", color=col[run], label=run)
        ax.axhline(cfg["robust_threshold"], color="C3", ls="--", lw=1)
        ax.set_xticks(range(3), list(TAXON_LABELS.values()), fontsize=8)
        ax.set(yscale="log", title=GRID_LABELS[g])
    axes[0].set_ylabel("median |Δμ| / σ_total")
    axes[0].legend(fontsize=6)
    fig.suptitle("Step 4 — median robustness ratio, all LOSO runs")
    fig.tight_layout()
    _save(fig, outdir, "s4_step4_robustness_runs")


def plot_degraded_skill(outdir, skill, runs=("main", "abl_no_degradation")):
    """MAE, NLL and 95 % coverage on native and degraded inputs."""
    grids = ["native"] + list(GRID_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric in zip(axes, ("mae", "nll", "cov95")):
        for i, run in enumerate(runs):
            for k, t in enumerate(TAXON_LABELS):
                r = skill[(skill["run"] == run) & (skill["taxon"] == t)].set_index("grid")
                y = np.minimum([r.loc[g, metric] for g in grids], 5.0 if metric == "mae" else np.inf)
                ax.plot(np.arange(4) + 0.08 * (k - 1), y, "o-" if i == 0 else "s--", color=f"C{k}",
                        mfc=None if i == 0 else "none", label=f"{t}, {run}")
        ax.set_xticks(range(4), grids, fontsize=8)
        ax.set_title({"mae": "MAE (×; clipped at 5)", "nll": "NLL, observed",
                      "cov95": "95 % coverage"}[metric], fontsize=9)
    axes[0].legend(fontsize=6)
    fig.suptitle("Step 4 — held-out skill on degraded inputs (LOSO)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step4_degraded_skill")


def step4(outdir, cfg=V.DEFAULT_VALID):
    data = load_data()[0]
    ds = data["train"]
    plot_degraded_spectra(outdir, ds, cfg)
    summaries, skill, main = [], [], None
    for run in [r for r in RUNS if V.has_scheme(V.run_path(r), "loso")]:
        native = V.cached(V.cache_path(run, "cv_loso", cfg),
                          lambda r=run: V.cv_predictions(V.run_path(r), ds, "loso", cfg), cfg)
        degs = {g: V.degraded_cv(run, data, "loso", g, cfg) for g in cfg["grids"]}
        summaries.append(V.robustness_summary(native, degs, cfg).assign(run=run))
        for g, p in [("native", native)] + list(degs.items()):
            skill.append(V.score_table(p, ds, cfg).rename_axis("taxon").reset_index()
                         .assign(grid=g, run=run))
        if run == "main":
            main = (native, degs)
    summary, skill = pd.concat(summaries, ignore_index=True), pd.concat(skill, ignore_index=True)
    plot_robustness(outdir, *main, cfg)
    plot_robustness_runs(outdir, summary, cfg)
    plot_degraded_skill(outdir, skill)
    summary.to_csv(os.path.join(outdir, "s4_step4_robustness.csv"), index=False)
    skill.to_csv(os.path.join(outdir, "s4_step4_degraded_skill.csv"), index=False)
    print(summary[summary["run"] == "main"].round(3).to_string())


# --- step 5 ---------------------------------------------------------------------

CRUISE_COL = {"AMT23": "C0", "AMT25": "C1", "AMT28": "C2"}
GROUPS_MAIN = ("pooled", "AMT23", "AMT25", "AMT28")


def plot_transfer_metrics(outdir, tab, lange):
    """MAE, NLL and 95 % coverage per taxon (rows), by cruise and pooled,
    for every model; Lange Table 3 (satellite, AMT20-28) MAE for context."""
    models = list(dict.fromkeys(tab["model"]))
    col = dict(_model_colours(models), moana_published="C3")
    ref = lange[lange["arrangement"] == "satellite_amt20_22_23_25_28"].set_index("taxon")
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for i, t in enumerate(TAXON_LABELS):
        for j, metric in enumerate(("mae", "nll", "cov95")):
            ax = axes[i, j]
            for k, m in enumerate(models):
                r = tab[(tab["model"] == m) & (tab["taxon"] == t)].set_index("scheme")
                if metric not in r or not np.isfinite(r[metric].astype(float)).any():
                    continue
                y = np.array([r.loc[g, metric] for g in GROUPS_MAIN], float)
                cap = 5.0 if metric == "mae" else (6.0 if metric == "nll" else np.inf)
                x = np.arange(4) - 0.25 + 0.5 * k / max(len(models) - 1, 1)
                ax.plot(x, np.minimum(y, cap), "o", color=col[m], label=m)
                for xi, yi in zip(x, y):
                    if yi > cap:
                        ax.annotate(f"{yi:.1f}", (xi, cap), xytext=(2, -9), textcoords="offset points",
                                    fontsize=6, color=col[m])
            if metric == "mae":
                ax.axhline(ref.loc[t, "mae"], color="k", ls="--", lw=0.8,
                           label="Lange T3, satellite, AMT20–28")
            if metric == "cov95":
                n = int(tab[(tab["model"] == "main") & (tab["taxon"] == t)
                            & (tab["scheme"] == "pooled")]["n"].iloc[0])
                ax.axhspan(*stats.binom.ppf([0.025, 0.975], n, 0.95) / n, color="0.9", zorder=0)
                ax.axhline(0.95, color="k", lw=0.8)
            ax.set_xticks(range(4), GROUPS_MAIN, fontsize=8)
            if i == 0:
                ax.set_title({"mae": "MAE (×; clipped at 5)", "nll": "NLL, observed (clipped at 6)",
                              "cov95": "95 % coverage (grey: binomial 95 %, pooled n)"}[metric], fontsize=9)
            if j == 0:
                ax.set_ylabel(TAXON_LABELS[t])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Step 5 — transfer to AMT23/25/28 (in situ Rrs, 2 nm grid), models trained on AMT24")
    fig.tight_layout()
    _save(fig, outdir, "s4_step5_metrics_by_cruise")


def plot_transfer_pred_vs_obs(outdir, preds, ds):
    """Row 1: main final/ model ± 1 sigma; row 2: published (filled) and
    retrained (open) MOANA; colour = cruise. Censored Pro drawn at the left
    edge; points beyond the axes at the edge."""
    lab, cr = V.observed_log10(ds), ds["cruise"].values
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.4))
    for k, (t, name) in enumerate(TAXON_LABELS.items()):
        o, c = lab["obs"][:, k], lab["cen"][:, k]
        lo, hi = np.nanmin(lab["y"][o, k]) - 0.6, np.nanmax(lab["y"][o, k]) + 0.6
        mu, sd = preds["main"]["mean"].values[:, k], preds["main"]["sigma"].values[:, k]
        ylo = min(lo, np.nanmin(mu - sd))
        for cruise, colr in CRUISE_COL.items():
            sel = o & (cr == cruise)
            axes[0, k].errorbar(lab["y"][sel, k], mu[sel], yerr=sd[sel], fmt="o", ms=4, lw=0.7,
                                color=colr, label=cruise)
            selc = c & (cr == cruise)
            if selc.any():
                axes[0, k].errorbar(np.full(selc.sum(), lo + 0.05), mu[selc], yerr=sd[selc], fmt="v",
                                    ms=6, lw=0.7, color=colr)
            for mod, fill in (("moana_published", True), ("moana_retrained", False)):
                pt = V.point_prediction(preds[mod])[:, k]
                yv = np.log10(np.clip(pt[sel], 10 ** lo, 10 ** hi))
                axes[1, k].plot(lab["y"][sel, k], yv, "o", ms=5, color=colr,
                                mfc=colr if fill else "none")
        for r, ylim in ((0, (ylo, hi)), (1, (lo, hi))):
            axes[r, k].plot([lo, hi], [lo, hi], "k:", lw=0.8)
            axes[r, k].set(xlim=(lo, hi), ylim=ylim)
        axes[0, k].set_title(name)
        axes[1, k].set_xlabel("observed log10(cells mL⁻¹)")
    axes[0, 0].set_ylabel("Claude Fun main (final/) ± 1σ")
    axes[1, 0].set_ylabel("MOANA: published (filled), retrained (open)")
    axes[0, 0].legend(fontsize=7, title="▼ censored, x arbitrary", title_fontsize=6)
    fig.suptitle("Step 5 — transfer predictions vs observations, coloured by cruise")
    fig.tight_layout()
    _save(fig, outdir, "s4_step5_pred_vs_obs")


def plot_transfer_calibration(outdir, preds, ds, cfg=V.DEFAULT_VALID):
    """Pooled PIT histograms (main, 10 bins) and reliability curves (main
    and the climatologies), observed labels."""
    lab, bins = V.observed_log10(ds), cfg["pit_bins"]
    models = _probabilistic(preds)
    col, lv = _model_colours(models), np.array(cfg["reliability_levels"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for k, name in enumerate(TAXON_LABELS.values()):
        o = lab["obs"][:, k]
        for m in models:
            sig = V.scoring_sigma(preds[m], lab, cfg)
            mu = preds[m]["mean"].values
            if m == "main":
                pit = V.pit_values(lab["y"][o, k], mu[o, k], sig[o, k])
                axes[0, k].bar(np.arange(bins) / bins, V.pit_histogram(pit, bins), width=1 / bins,
                               align="edge", edgecolor="w", color=col[m])
                axes[0, k].axhspan(*stats.binom.ppf([0.025, 0.975], o.sum(), 1 / bins), color="0.85",
                                   zorder=0)
                axes[0, k].set(xlim=(0, 1), title=f"{name}: PIT, main (n = {o.sum()})")
            axes[1, k].plot(lv, V.reliability_curve(lab["y"][o, k], mu[o, k], sig[o, k], lv), "o-",
                            ms=3, color=col[m], label=m)
        axes[1, k].plot([0, 1], [0, 1], "k:", lw=0.8)
        axes[1, k].set(xlim=(0, 1), ylim=(0, 1), xlabel="nominal coverage")
    axes[1, 0].set_ylabel("empirical coverage")
    axes[1, 0].legend(fontsize=7)
    fig.suptitle("Step 5 — transfer calibration, pooled (grey: binomial 95 % for uniform)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step5_calibration")


def plot_transfer_strata(outdir, tab):
    """Main's MAE, NLL, 68 % coverage and joint 68 % coverage by Brewin QC
    stratum (pooled cruises)."""
    strata = [g for g in dict.fromkeys(tab["scheme"]) if g.startswith(("cloud", "glint"))]
    m = tab[tab["model"] == "main"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, metric in zip(axes[:3], ("mae", "nll", "cov68")):
        for k, t in enumerate(TAXON_LABELS):
            r = m[m["taxon"] == t].set_index("scheme")
            ax.plot(np.arange(len(strata)) + 0.1 * (k - 1), [r.loc[g, metric] for g in strata], "o",
                    color=f"C{k}", label=t)
        ax.set_title({"mae": "MAE (×)", "nll": "NLL, observed", "cov68": "68 % coverage"}[metric],
                     fontsize=9)
    j = m[m["taxon"] == "joint"].set_index("scheme")
    axes[3].plot(range(len(strata)), [j.loc[g, "cov68_joint"] for g in strata], "ks", label="68 %")
    axes[3].plot(range(len(strata)), [j.loc[g, "cov95_joint"] for g in strata], "k^", label="95 %")
    axes[3].set_title("joint ellipsoid coverage", fontsize=9)
    for ax in axes:
        ax.set_xticks(range(len(strata)), [f"{g}\n(n = {int(m[(m['scheme'] == g) & (m['taxon'] == 'syn')]['n'].iloc[0])})"
                                           for g in strata], fontsize=7)
    axes[2].axhline(0.68, color="k", lw=0.8)
    axes[0].legend(fontsize=7)
    axes[3].legend(fontsize=7)
    fig.suptitle("Step 5 — main (final/) on the transfer set, by Brewin QC stratum")
    fig.tight_layout()
    _save(fig, outdir, "s4_step5_qc_strata")


def step5(outdir, cfg=V.DEFAULT_VALID):
    data = load_data()[0]
    tr = data["transfer"]
    preds = V.transfer_predictions(data, cfg)
    tab = V.transfer_table(preds, tr, cfg)
    paired = V.paired_differences(preds, "main", tr, cfg)
    tab.rename(columns={"scheme": "group"}).to_csv(os.path.join(outdir, "s4_step5_metrics.csv"), index=False)
    paired.to_csv(os.path.join(outdir, "s4_step5_paired_vs_main.csv"), index=False)
    plot_transfer_metrics(outdir, tab, V.lange_tables())
    plot_transfer_pred_vs_obs(outdir, preds, tr)
    plot_transfer_calibration(outdir, preds, tr, cfg)
    plot_transfer_strata(outdir, tab)
    print(tab[(tab["scheme"] == "pooled")][["model", "taxon", "n", "bias", "mae", "r2", "nll", "crps",
                                            "cov68", "cov95"]].round(3).to_string())


# --- step 6 ---------------------------------------------------------------------

PIGMENTS = ((435, 445, "Chl a"), (495, 565, "PE (Syn)"), (670, 680, "Chl a"))


def _pigments(ax):
    for lo, hi, lab in PIGMENTS:
        ax.axvspan(lo, hi, color="g" if "Chl" in lab else "m", alpha=0.07, lw=0)


def plot_known_answer(outdir, summary, maps):
    """MOANA as a black box: Stage 2 IG vs analytic J * dRrs (rows 1, 3) and
    occlusion vs the Jacobian first-order prediction (rows 2, 4)."""
    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    for r, src in enumerate(("retrained", "published")):
        m, sm = maps[src], summary[src]
        sp = np.gradient(m["wavelength"])
        for k, (t, name) in enumerate(TAXON_LABELS.items()):
            ax = axes[2 * r, k]
            ax.plot(m["wavelength"], np.abs(m["ig"][..., k]).mean(0) / sp, "C0-", lw=1.5,
                    label="IG (Stage 2 code), mean |·|")
            ax.plot(m["wavelength"], np.abs(m["jdr"][..., k]).mean(0) / sp, "k--", lw=1,
                    label="analytic J·ΔRrs, mean |·|")
            ax.set_title(f"{src} MOANA, {name}: IG median r = {sm[t]['ig_corr_median']:.3f} "
                         f"({'pass' if sm[t]['pass_ig'] else 'FAIL'})", fontsize=8)
            ax.set_xlim(400, 700)
            _pigments(ax)
            ax = axes[2 * r + 1, k]
            a, b = np.abs(m["occ"][..., k]).mean(1), np.abs(m["first_order"][..., k]).mean(1)
            ax.plot(m["window"], a, "C1o-", ms=3, label="occlusion (MOANA interpolates the gap)")
            ax.plot(m["window"], b, "k--", lw=1, label="first order: J·(bridged − Rrs)")
            for w in sm[t]["occ_top3"]:
                ax.axvline(w, color="C1", lw=0.6, alpha=0.6)
            ax.set_title(f"occlusion top-3 ⊂ Jacobian top-5: "
                         f"{'pass' if sm[t]['pass_occlusion'] else 'FAIL'}", fontsize=8)
            ax.set_xlim(400, 700)
            _pigments(ax)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("wavelength (nm)")
    fig.suptitle("Step 6 — known answer: attribution methods on MOANA (AMT24, native scale: "
                 "Pro cells mL⁻¹, Syn/Peuk log10)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step6_moana_known_answer")


def plot_cf_maps(outdir, grid, summ, summ_rand, windows, overlay, summ_untr):
    """Claude Fun (main, LOSO hold-outs): mean |IG density| with the 16-84 %
    spread over folds and the randomised-head map; MOANA's J*dRrs per nm on
    a twin axis; occlusion |dmu| and dsigma per window."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), sharex=True)
    for k, name in enumerate(TAXON_LABELS.values()):
        ax = axes[0, k]
        ax.fill_between(grid, summ["ig_lo"][:, k], summ["ig_hi"][:, k], color="C0", alpha=0.2,
                        label="16–84 % over folds")
        ax.plot(grid, summ["ig_abs"][:, k], "C0-", lw=1.5, label="Claude Fun, mean |IG|")
        ax.plot(grid, summ_rand["ig_abs"][:, k], color="0.4", ls=":", lw=1.2, label="randomised head")
        ax.plot(grid, summ_untr["ig_abs"][:, k], color="C4", ls="--", lw=0.9, label="untrained model")
        tw = ax.twinx()
        for src, st in (("published", "k--"), ("retrained", "k-.")):
            tw.plot(grid, np.nanmean(np.abs(overlay[src][..., k]), axis=0), st, lw=0.8,
                    label=f"MOANA {src}, mean |J·ΔRrs|")
        tw.tick_params(labelsize=7)
        if k == 2:
            tw.set_ylabel("MOANA (log10 per nm)", fontsize=8)
            tw.legend(fontsize=6, loc="upper right")
        fc = summ["ig_fold_corr"][:, k]
        ax.set_title(f"{name}: integrated gradients (μ); fold shape r median {np.median(fc):.2f}",
                     fontsize=9)
        _pigments(ax)
        ax = axes[1, k]
        ax.fill_between(windows, summ["occ_lo"][:, k], summ["occ_hi"][:, k], color="C1", alpha=0.2)
        ax.plot(windows, summ["occ_abs"][:, k], "C1o-", ms=3, label="Claude Fun, mean |Δμ|")
        ax.plot(windows, summ_rand["occ_abs"][:, k], color="0.4", ls=":", label="randomised head")
        ax.plot(windows, summ_untr["occ_abs"][:, k], color="C4", ls="--", lw=0.9, label="untrained model")
        ax.set_title("occlusion: mean |Δμ| (dex), 10 nm windows", fontsize=9)
        _pigments(ax)
        ax = axes[2, k]
        ax.plot(windows, summ["dsig"][:, k], "C2o-", ms=3, label="Claude Fun, mean Δσ")
        ax.plot(windows, summ_rand["dsig"][:, k], color="0.4", ls=":", label="randomised head")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title("occlusion: mean Δσ_total (dex)", fontsize=9)
        ax.set_xlabel("wavelength (nm)")
        _pigments(ax)
    axes[0, 0].set_ylabel("|IG| density (log10 per nm)")
    axes[0, 0].legend(fontsize=6, loc="upper right")
    axes[1, 0].legend(fontsize=7)
    axes[2, 0].legend(fontsize=7)
    fig.suptitle("Step 6 — Claude Fun attribution, main run, LOSO held-out samples (n = 26); "
                 "shading: Chl a (green), phycoerythrin (magenta)")
    fig.tight_layout()
    _save(fig, outdir, "s4_step6_cf_maps")


def step6(outdir, cfg=V.DEFAULT_VALID):
    import xarray as xr
    from epft_up.claude_fun import attribution as A
    from epft_up.claude_fun.algorithm import DEFAULT_MODEL
    from epft_up.claude_fun.train import load_standardisation
    data = load_data()[0]
    ds = data["train"]
    s_R = load_standardisation(os.path.join(V.run_path("main"), "final"))["s_R"]
    summary, kmaps = V.moana_known_answer(ds, s_R, DEFAULT_MODEL)
    plot_known_answer(outdir, summary, kmaps)
    with open(os.path.join(outdir, "s4_step6_known_answer.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    passed = all(v["pass_ig"] and v["pass_occlusion"] for src in summary.values() for v in src.values())
    print("known answer passed:", passed)
    if not passed:
        return                                    # S4.10: no Claude Fun map before the check passes
    wl = ds["wavelength"].values
    grid = wl[(wl >= DEFAULT_MODEL["wl_range_nm"][0]) & (wl <= DEFAULT_MODEL["wl_range_nm"][1])]
    variants = {"trained": (False, ""), "head": (True, "_random"), "all": ("all", "_untrained")}
    maps = {}
    for key, (rand, suffix) in variants.items():
        path = V.cache_path("main", f"attr_loso{suffix}", cfg)
        if not os.path.exists(path):
            V.cf_attribution_maps(V.run_path("main"), ds, "loso", grid, rand).to_netcdf(path)
        maps[key] = xr.open_dataset(path).load()
    summ, summ_r, summ_u = (V.summarise_maps(maps[k]) for k in ("trained", "head", "all"))
    overlay = V.moana_overlay(V.run_path("main"), ds, "loso", grid, DEFAULT_MODEL)
    windows = maps["trained"]["window"].values
    plot_cf_maps(outdir, grid, summ, summ_r, windows, overlay, summ_u)
    sim = V.map_similarity(summ["ig_abs"], summ_r["ig_abs"])
    occ_sim = V.map_similarity(summ["occ_abs"], summ_r["occ_abs"])
    sim_u = V.map_similarity(summ["ig_abs"], summ_u["ig_abs"])
    occ_sim_u = V.map_similarity(summ["occ_abs"], summ_u["occ_abs"])
    moana_corr = {src: [float(np.corrcoef(summ["ig_abs"][:, k],
                                          np.nanmean(np.abs(overlay[src][..., k]), axis=0))[0, 1])
                        for k in range(3)] for src in overlay}
    out = xr.Dataset(
        {**{f"{n}": (("wavelength", "taxon"), summ[n]) for n in ("ig_abs", "ig_lo", "ig_hi", "ig_draw_sd")},
         "ig_fold_corr": (("sample", "taxon"), summ["ig_fold_corr"]),
         **{f"{n}": (("window", "taxon"), summ[n]) for n in ("occ_abs", "occ_lo", "occ_hi", "dsig")},
         "ig_abs_randomised": (("wavelength", "taxon"), summ_r["ig_abs"]),
         "occ_abs_randomised": (("window", "taxon"), summ_r["occ_abs"]),
         "dsig_randomised": (("window", "taxon"), summ_r["dsig"]),
         "ig_abs_untrained": (("wavelength", "taxon"), summ_u["ig_abs"]),
         "occ_abs_untrained": (("window", "taxon"), summ_u["occ_abs"]),
         **{f"moana_{src}_abs": (("wavelength", "taxon"), np.nanmean(np.abs(v), axis=0))
            for src, v in overlay.items()}},
        coords={"wavelength": grid, "window": windows, "taxon": list(TAXON_LABELS)},
        attrs={"units_ig": "log10(cells mL-1) nm-1", "units_occ": "log10(cells mL-1)",
               "samples": "main run, LOSO held-out, 26", "draws_ig": A.DEFAULT_ATTR["ig_draws"],
               "draws_occ": A.DEFAULT_ATTR["n_draws"]})
    out.to_netcdf(os.path.join(outdir, "s4_step6_cf_maps.nc"))
    stats_out = {"ig_completeness_max": summ["completeness_max"].tolist(),
                 "ig_vs_randomised_corr": sim["corr"].tolist(), "ig_trained_over_randomised": sim["ratio"].tolist(),
                 "occ_vs_randomised_corr": occ_sim["corr"].tolist(),
                 "occ_trained_over_randomised": occ_sim["ratio"].tolist(),
                 "ig_vs_untrained_corr": sim_u["corr"].tolist(), "ig_trained_over_untrained": sim_u["ratio"].tolist(),
                 "occ_vs_untrained_corr": occ_sim_u["corr"].tolist(),
                 "ig_between_taxa_corr": np.corrcoef(summ["ig_abs"].T).tolist(),
                 "ig_between_taxa_corr_untrained": np.corrcoef(summ_u["ig_abs"].T).tolist(),
                 "ig_share_below_445nm_untrained": [float(summ_u["ig_abs"][grid < 445, k].sum()
                                                          / summ_u["ig_abs"][:, k].sum()) for k in range(3)],
                 "ig_vs_moana_corr": moana_corr,
                 "ig_peak_nm": [float(grid[np.nanargmax(summ["ig_abs"][:, k])]) for k in range(3)],
                 "occ_peak_nm": [float(windows[np.argmax(summ["occ_abs"][:, k])]) for k in range(3)],
                 "ig_fold_corr_median": np.median(summ["ig_fold_corr"], axis=0).tolist(),
                 "ig_fold_corr_p16": np.percentile(summ["ig_fold_corr"], 16, axis=0).tolist(),
                 "ig_share_below_445nm": [float(summ["ig_abs"][grid < 445, k].sum() / summ["ig_abs"][:, k].sum())
                                          for k in range(3)]}
    with open(os.path.join(outdir, "s4_step6_cf_maps.json"), "w") as fh:
        json.dump(stats_out, fh, indent=1)
    print(json.dumps(stats_out, indent=1))


def step1(outdir):
    plot_pit_synthetic(outdir)
    plot_reliability_synthetic(outdir)
    prediction_smoke(outdir)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    outdir = args.outdir or os.path.join(derived_root(DEFAULT_PIPELINE), "reports", "stage4")
    os.makedirs(outdir, exist_ok=True)
    {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6}[args.step](outdir)


if __name__ == "__main__":
    main()
