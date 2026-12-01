"""Stage 3 verification plots (cf_design.md, S3.7).

Usage: python -m epft_up.claude_fun.scripts.stage3_plots --step 1 [--outdir DIR]
Default outdir: <DERIVED_ROOT>/reports/stage3/ (needs $OS_COLOR).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from epft_up.claude_fun import train as cf_train  # noqa: E402
from epft_up.claude_fun.algorithm import DEFAULT_MODEL, prepare_inputs, prepare_labels  # noqa: E402
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root  # noqa: E402

TAXON_LABELS = ("Prochlorococcus", "Synechococcus", "picoeukaryotes")
COL = {"train": "C0", "transfer": "C1"}


def _save(fig, outdir, name):
    path = os.path.join(outdir, f"{name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# --- step 1 ---------------------------------------------------------------------

def _raw_features(ds, cfg=DEFAULT_MODEL):
    """Rrs and sigma over all bands in the model range (sr-1) and SST (degC)."""
    lo, hi = cfg["wl_range_nm"]
    wl = ds["wavelength"].values
    sel = (wl >= lo) & (wl <= hi)
    r, s = ds["rrs"].values[:, sel], ds["sigma_rrs"].values[:, sel]
    ok = np.isfinite(r) & np.isfinite(s)
    return {"rrs": r[ok], "sigma": s[ok], "sst": ds["sst"].values}


def _std_features(ds, st):
    """r, u over real tokens and the z-scored SST, via Stage 2's prepare_inputs."""
    x = prepare_inputs(ds, st)
    return {"rrs": x["tokens"][..., 0][x["mask"]], "sigma": x["tokens"][..., 1][x["mask"]],
            "sst": x["sst"][:, 0]}


def _label_panel(ax, ds, k, st, standardised, colour, name):
    """Histogram of observed labels; censored entries as triangles at their threshold."""
    lab = prepare_labels(ds, st)
    if standardised:
        y, thr = lab["y"][lab["obs"][:, k] > 0, k], lab["thr"][lab["cen"][:, k] > 0, k]
    else:
        yo, yc = cf_train.label_log10(ds)[k]
        y, thr = yo, yc
    ax.hist(y, bins=15, color=colour, alpha=0.5, density=True, label=f"{name} observed")
    if thr.size:
        ax.plot(thr, np.zeros_like(thr), "v", color=colour, ms=9, mec="k",
                label=f"{name} censored ({thr.size}) at DL")


def _normal_curve(ax, m, s):
    x = np.linspace(*ax.get_xlim(), 300)
    ax.plot(x, stats.norm.pdf(x, m, s), "k--", lw=1, label=f"fitted N({m:.2f}, {s:.2f}²)")


def plot_feature_distributions(data, st, outdir):
    """Before/after standardisation, fitted on all AMT24 samples (the final/
    fit). AMT24 = training samples; transfer = held out for this fit."""
    fig, axes = plt.subplots(2, 6, figsize=(24, 7.5))
    units = ("Rrs, sr⁻¹", "σ_Rrs, sr⁻¹", "SST, °C")
    names = ("r = Rrs/s_R", "u = σ/s_R", "SST z-score")
    for row, fn in enumerate((_raw_features, lambda d: _std_features(d, st))):
        for c, key in enumerate(("rrs", "sigma", "sst")):
            ax = axes[row, c]
            for name, ds in data.items():
                ax.hist(fn(ds)[key], bins=40, density=True, alpha=0.5, color=COL[name],
                        label="AMT24 (training)" if name == "train" else "AMT23/25/28 (held out)")
            ax.set_xlabel(units[c] if row == 0 else names[c])
            ax.set_ylabel("density")
        for k in range(3):
            ax = axes[row, 3 + k]
            for name, ds in data.items():
                _label_panel(ax, ds, k, st, row == 1, COL[name],
                             "AMT24" if name == "train" else "transfer")
            m, s = (0.0, 1.0) if row else (st["y_mean"][k], st["y_std"][k])
            _normal_curve(ax, m, s)
            ax.set_xlabel(f"{TAXON_LABELS[k]}, " + ("standardised" if row
                                                     else "log10 cells mL⁻¹"))
    axes[1, 0].axvline(1.0, color="k", ls=":", lw=1, label="training median = 1")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    for k in range(3):
        axes[0, 3 + k].legend(fontsize=7)
    fig.suptitle("Step 1 — features before (top) and after (bottom) standardisation; "
                 "statistics fitted on all 26 AMT24 samples (final/)")
    fig.tight_layout()
    _save(fig, outdir, "s3_step1_feature_distributions")


def pro_options(ds):
    """Pro label statistics under the three step-1 options (a, b, c)."""
    yo, yc = cf_train.label_log10(ds)[0]
    sub = np.r_[yo, yc]
    out = {"a_observed_only": (yo.mean(), yo.std()),
           "b_dl_substituted": (sub.mean(), sub.std()),
           "c_censored_normal": cf_train.censored_normal_fit(yo, yc)}
    return {k: {"mean": float(m), "std": float(s),
                "dl_standardised": float((yc[0] - m) / s) if yc.size else None,
                "observed_spread_standardised": float(yo.std() / s),
                "model_P_below_dl": float(stats.norm.cdf((yc[0] - m) / s)) if yc.size else None}
            for k, (m, s) in out.items()}


def plot_pro_options(ds, outdir):
    """Pro labels against SST, and the three candidate normal fits."""
    yo, yc = cf_train.label_log10(ds)[0]
    cen = ds["censored"].values[:, 0]
    sst = ds["sst"].values
    opts = pro_options(ds)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    a.plot(sst[~cen], yo, "o", color="C0", label="observed")
    a.plot(sst[cen], yc, "v", color="C3", ms=9, mec="k", label="censored, at DL")
    a.set_xlabel("SST, °C")
    a.set_ylabel("Prochlorococcus, log10 cells mL⁻¹")
    a.legend()
    a.set_title("AMT24 Pro against SST")
    x = np.linspace(-2, 7, 600)
    b.hist(yo, bins=12, density=True, color="C0", alpha=0.4, label="observed")
    b.plot(yc, np.zeros_like(yc), "v", color="C3", ms=9, mec="k", label="censored, at DL")
    for (name, o), c in zip(opts.items(), ("C2", "C4", "k")):
        b.plot(x, stats.norm.pdf(x, o["mean"], o["std"]), color=c,
               label=f"{name}: {o['mean']:.2f} ± {o['std']:.2f}; DL at "
                     f"{o['dl_standardised']:.1f} σ")
    b.set_yscale("log")
    b.set_ylim(1e-3, 5)
    b.set_xlabel("Prochlorococcus, log10 cells mL⁻¹")
    b.set_ylabel("density (log)")
    b.legend(fontsize=8)
    b.set_title("Candidate standardisations")
    fig.tight_layout()
    _save(fig, outdir, "s3_step1_pro_options")
    return opts


def step1(outdir):
    data, hashes = cf_train.load_data()
    st = cf_train.fit_standardisation(data["train"])
    plot_feature_distributions(data, st, outdir)
    opts = plot_pro_options(data["train"], outdir)
    summary = {"standardisation_all_amt24": st, "pro_options": opts, "data_hashes": hashes}
    with open(os.path.join(outdir, "s3_step1_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


# --- step 2 ---------------------------------------------------------------------

ROLE_COLOURS = {"held out": "C3", "inner validation": "C1", "fit": "C0"}


def _roles(stations, held, val):
    """Role code per station: 0 fit, 1 inner validation, 2 held out."""
    return np.array([2 if s in held else 1 if s in val else 0 for s in stations])


def plot_fold_map(ds, folds, outdir):
    """Stations on lon/lat, coloured by latitude block (LOSO: one per station)."""
    names, lat = cf_train.station_table(ds)
    lon = np.array([ds["lon"].values[ds["station"].values.astype(str) == n].mean() for n in names])
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
    a.scatter(lon, lat, c=np.arange(names.size), cmap="tab20b", s=50, ec="k")
    for x, y, n in zip(lon, lat, names):
        a.annotate(n.replace("CTDS", ""), (x, y), xytext=(4, 0), textcoords="offset points",
                   fontsize=7, va="center")
    a.set_title(f"LOSO: {len(folds['loso'])} folds, one station each")
    for k, held in folds["lat"].items():
        sel = np.isin(names, held)
        b.scatter(lon[sel], lat[sel], s=60, ec="k", color=f"C{int(k)}",
                  label=f"block {k}: {sel.sum()} stations, {lat[sel].max():.1f} to "
                        f"{lat[sel].min():.1f}°N")
    b.set_title(f"Latitude-blocked: {len(folds['lat'])} folds")
    b.legend(fontsize=8, loc="upper left")
    for ax in (a, b):
        ax.set_xlabel("longitude, °E")
        ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")
    a.set_ylabel("latitude, °N")
    fig.suptitle("Step 2 — AMT24 stations and folds (station numbers = CTDS###)")
    fig.tight_layout()
    _save(fig, outdir, "s3_step2_folds_map")


def _role_matrix(ax, names, lat, fd, inner, title, censored):
    """Rows = folds, columns = stations north to south, colour = role."""
    from matplotlib.colors import ListedColormap
    m = np.array([_roles(names, set(held), set(inner[k])) for k, held in fd.items()])
    ax.imshow(m, cmap=ListedColormap([ROLE_COLOURS[r] for r in ("fit", "inner validation",
                                                                   "held out")]),
              vmin=0, vmax=2, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(names.size))
    ax.set_xticklabels([f"{x:.0f}" + ("*" if c else "") for x, c in zip(lat, censored)],
                       fontsize=7, rotation=90)
    ax.set_yticks(np.arange(len(fd)))
    ax.set_yticklabels(list(fd), fontsize=7)
    ax.set_ylabel("fold")
    ax.set_xlabel("station latitude, °N (north → south; * = Pro censored)")
    ax.set_title(title)


def plot_folds_vs_latitude(ds, folds, inner, outdir):
    names, lat = cf_train.station_table(ds)
    st = ds["station"].values.astype(str)
    censored = [bool(ds["censored"].values[st == n, 0].any()) for n in names]
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 13), gridspec_kw={"height_ratios": [4, 1.3]})
    _role_matrix(a, names, lat, folds["loso"], inner["loso"], "LOSO", censored)
    _role_matrix(b, names, lat, folds["lat"], inner["lat"], "Latitude-blocked", censored)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ROLE_COLOURS.values()]
    a.legend(handles, list(ROLE_COLOURS), loc="upper right", fontsize=8, framealpha=1)
    fig.suptitle("Step 2 — station role in every fold (inner validation = early-stopping "
                 "split, 20 % of training stations, S3.3)")
    fig.tight_layout()
    _save(fig, outdir, "s3_step2_folds_vs_latitude")


def fold_summary(ds, folds, inner):
    """Per fold: sizes, censored Pro on each side, SST ranges, standardisation."""
    out = {}
    for sch, fd in folds.items():
        for k, held in fd.items():
            tr, ho = cf_train.fold_indices(ds, held)
            st = cf_train.fit_standardisation(ds.isel(sample=tr))
            cen, sst = ds["censored"].values[:, 0], ds["sst"].values
            out[f"{sch}_{k}"] = {
                "n_train": int(tr.size), "n_held_out": int(ho.size),
                "n_inner_val": len(inner[sch][k]),
                "pro_censored_train": int(cen[tr].sum()), "pro_censored_held": int(cen[ho].sum()),
                "sst_train": [float(sst[tr].min()), float(sst[tr].max())],
                "sst_held": [float(sst[ho].min()), float(sst[ho].max())],
                "held_sst_outside_train": bool(sst[ho].min() < sst[tr].min()
                                               or sst[ho].max() > sst[tr].max()),
                "standardisation": st}
    return out


def plot_fold_standardisation(summary, full, outdir):
    """Extra: how the fitted statistics move between folds."""
    keys = [("s_R", None, "s_R, sr⁻¹"), ("sst_mean", None, "SST mean, °C"),
            ("sst_std", None, "SST std, °C")]
    keys += [("y_mean", k, f"{t} mean, log10") for k, t in enumerate(("Pro", "Syn", "Peuk"))]
    keys += [("y_std", k, f"{t} std, log10") for k, t in enumerate(("Pro", "Syn", "Peuk"))]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    for ax, (key, k, lab) in zip(axes.ravel(), keys):
        for sch, mk, c in (("loso", "o", "C0"), ("lat", "s", "C3")):
            names = [n for n in summary if n.startswith(sch + "_")]
            v = [summary[n]["standardisation"][key] for n in names]
            v = [x[k] for x in v] if k is not None else v
            ax.plot(np.arange(len(v)), v, mk, color=c, label=sch)
        ref = full[key][k] if k is not None else full[key]
        ax.axhline(ref, color="k", ls=":", lw=1, label="all 26 (final/)")
        ax.set_ylabel(lab)
        ax.set_xlabel("fold index")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Step 2 (extra) — standardisation fitted on each fold's training samples")
    fig.tight_layout()
    _save(fig, outdir, "s3_step2_fold_standardisation")


def step2(outdir):
    data, _ = cf_train.load_data()
    ds = data["train"]
    folds = cf_train.make_folds(ds)
    inner = cf_train.make_inner_splits(ds, folds)
    plot_fold_map(ds, folds, outdir)
    plot_folds_vs_latitude(ds, folds, inner, outdir)
    summary = fold_summary(ds, folds, inner)
    plot_fold_standardisation(summary, cf_train.fit_standardisation(ds), outdir)
    cf_train.save_folds(folds, inner, os.path.join(outdir, "step2_folds"))
    with open(os.path.join(outdir, "s3_step2_summary.json"), "w") as fh:
        json.dump({"folds": folds, "inner": inner, "per_fold": summary}, fh, indent=1)
    for n, v in summary.items():
        if n.startswith("lat") or v["held_sst_outside_train"]:
            print(n, {x: v[x] for x in v if x != "standardisation"},
                  "Pro %.2f±%.2f" % (v["standardisation"]["y_mean"][0],
                                     v["standardisation"]["y_std"][0]))


# --- step 3 ---------------------------------------------------------------------

def _example_samples(ds):
    """Two contrasting spectra: the northernmost station (green, productive)
    and the station with the highest Rrs(443)/Rrs(555) (blue, gyre)."""
    wl = ds["wavelength"].values
    r = ds["rrs"].values
    ratio = r[:, np.argmin(np.abs(wl - 443))] / r[:, np.argmin(np.abs(wl - 555))]
    north = int(np.argmax(ds["lat"].values))
    return [north, int(np.argmax(ratio))]


def _band(ax, wl, r, s, colour, label, lw=1.5, marker=None):
    ax.fill_between(wl, r - s, r + s, color=colour, alpha=0.25, lw=0)
    ax.plot(wl, r, color=colour, lw=lw, marker=marker, ms=3, label=label)


def _native(ds, i, lo=400, hi=700):
    wl = ds["wavelength"].values
    sel = (wl >= lo) & (wl <= hi)
    return wl[sel], ds["rrs"].values[i, sel], ds["sigma_rrs"].values[i, sel]


def _aug_row(axes, ds, i, kind, rng):
    aug = cf_train.DEFAULT_TRAIN["augment"]
    wl, r, s = _native(ds, i)
    ax = axes
    _band(ax, wl, r, s, "k", "original (bin median ± σ)", lw=2)
    if kind == "replicate":
        for j in range(4):
            mr, ms = cf_train.member_spectrum(ds, i, rng)
            sel = (ds["wavelength"].values >= 400) & (ds["wavelength"].values <= 700)
            _band(ax, wl, mr[sel], ms[sel], f"C{j}", f"member draw {j + 1}", lw=0.8)
    elif kind == "noise":
        for j in range(3):
            ax.plot(wl, cf_train.add_noise(r, s, rng), color=f"C{j}", lw=0.8,
                    label=f"noise draw {j + 1}")
    elif kind == "degradation":
        for j, (fwhm, sp) in enumerate([(5.0, 2.5), (15.0, 10.0)]):
            c = cf_train.regular_grid(sp, rng.uniform(0, sp), 400, 700)
            w2, r2, s2 = cf_train.degrade(wl, r, s, fwhm, c, 400, 700, aug["edge"],
                                          aug["sigma_floor_after"])
            _band(ax, w2, r2, s2, f"C{j + 1}", f"FWHM {fwhm:g} nm on {sp:g} nm grid "
                  f"({w2.size} bands)", lw=1, marker="o")
    elif kind == "dropout":
        for j, f in enumerate([0.3, 0.7]):
            k = cf_train.band_dropout(wl.size, f, rng)
            ax.errorbar(wl[k] + 0.6 * j, r[k], s[k], fmt="o", ms=3, color=f"C{j + 1}",
                        label=f"keep {f:.0%} ({k.sum()} bands)")
    elif kind == "combined":
        for j in range(5):
            w2, r2, s2 = cf_train.augment_spectrum(*_member_or_median(ds, i, rng), rng, aug,
                                                   replicate=True)
            ax.errorbar(w2, r2, s2, fmt=".-", lw=0.6, ms=3, color=f"C{j}",
                        label=f"full draw {j + 1} ({w2.size} bands)")
    ax.set_xlabel("wavelength, nm")
    ax.set_ylabel("Rrs, sr⁻¹")
    ax.legend(fontsize=7)


def _member_or_median(ds, i, rng):
    m, s = cf_train.member_spectrum(ds, i, rng)
    return ds["wavelength"].values, m, s


def plot_augmentation(ds, outdir, seed=0):
    rng = np.random.default_rng(seed)
    kinds = ("replicate", "noise", "degradation", "dropout", "combined")
    idx = _example_samples(ds)
    fig, axes = plt.subplots(len(kinds), 2, figsize=(15, 4 * len(kinds)))
    for c, i in enumerate(idx):
        for r, kind in enumerate(kinds):
            _aug_row(axes[r, c], ds, i, kind, rng)
            axes[r, c].set_title(f"{kind} — {ds['station'].values[i]} "
                                 f"({ds['lat'].values[i]:.1f}°N)")
    fig.suptitle("Step 3 — original vs augmented spectra (shading / error bars = σ_Rrs)", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    _save(fig, outdir, "s3_step3_augmentation")


def plot_sigma_degradation(ds, outdir):
    """Relative sigma before and after degradation: propagated vs floored."""
    i = _example_samples(ds)[1]
    wl, r, s = _native(ds, i)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, (fwhm, sp) in zip(axes, [(5.0, 2.5), (15.0, 10.0)]):
        c = cf_train.regular_grid(sp, 0.0, 400, 700)
        ax.plot(wl, s / r, "k", lw=2, label="native σ/Rrs")
        _, r2, sp_ = cf_train.degrade(wl, r, s, fwhm, c, 400, 700, floor=False)
        _, _, sf = cf_train.degrade(wl, r, s, fwhm, c, 400, 700, floor=True)
        ax.plot(c, sp_ / r2, "o-", ms=3, color="C1", label="propagated (independent bands)")
        ax.plot(c, sf / r2, "s-", ms=3, color="C2", label="after S1.3 floor (used)")
        ax.set_title(f"FWHM {fwhm:g} nm, {sp:g} nm grid — {ds['station'].values[i]}")
        ax.set_xlabel("wavelength, nm")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("σ_Rrs / Rrs")
    fig.tight_layout()
    _save(fig, outdir, "s3_step3_sigma_degradation")


def plot_token_counts(ds, outdir, n_epochs=200, seed=1):
    """Tokens per augmented spectrum over many epochs (sets the padding)."""
    rng = np.random.default_rng(seed)
    aug = cf_train.DEFAULT_TRAIN["augment"]
    n = [w.size for _ in range(n_epochs) for w, _, _ in cf_train.augmented_spectra(ds, rng, aug)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(n, bins=np.arange(0, 160, 3), color="C0")
    ax.axvline(86, color="k", ls=":", label="native AMT24 (86)")
    ax.axvline(151, color="C1", ls=":", label="2 nm grid (151)")
    ax.set_xlabel("tokens per augmented spectrum")
    ax.set_ylabel("count")
    ax.set_title(f"{n_epochs} epochs × {ds.sizes['sample']} samples; median {np.median(n):.0f}")
    ax.legend()
    _save(fig, outdir, "s3_step3_token_counts")
    return {"median": float(np.median(n)), "min": int(min(n)), "max": int(max(n))}


def step3(outdir):
    ds = cf_train.load_data()[0]["train"]
    plot_augmentation(ds, outdir)
    plot_sigma_degradation(ds, outdir)
    print("token counts", plot_token_counts(ds, outdir))


# --- step 4 ---------------------------------------------------------------------

# Stage 2 minimal fit on the synthetic test set (stage2_report.md, S2.12 table).
STAGE2_SYNTH = {"rmse": [0.153, 0.174, 0.155], "cov68": [0.719, 0.726, 0.694],
                "cov95": [0.965, 0.966, 0.962], "aleatoric_sigma": [0.162, 0.185, 0.159]}

# Trainer settings that mirror Stage 2's minimal fit for the synthetic check:
# batch 64, at most 200 epochs, patience 25, no augmentation (synthetic data
# have no member spectra; Stage 2 trained without augmentation).
SYNTH_TRAIN = {"batch_size": 64, "max_epochs": 200, "patience": 25}


def plot_loss_curves(res, outdir, name, title):
    """Inner run and refit: NLL, inner-validation NLL, KL term, total, LR."""
    ih, h, n_ep = res["inner_history"], res["history"], res["n_epochs"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    a = axes[0]
    a.plot(ih["epoch"] + 1, ih["nll"], color="C0", lw=0.8, label="inner fit, train NLL")
    a.plot(ih["epoch"] + 1, ih["val_nll"], color="C1", lw=0.8, label="inner validation NLL")
    a.plot(h["epoch"] + 1, h["nll"], color="C2", lw=0.8, label="refit, train NLL")
    a.set_ylabel("NLL per label (standardised)")
    axes[1].plot(ih["epoch"] + 1, ih["kl_term"], color="C0", label="inner fit: β KL / N")
    axes[1].plot(h["epoch"] + 1, h["kl_term"], color="C2", label="refit: β KL / N")
    axes[1].set_ylabel("KL term per label, nats")
    axes[2].plot(ih["epoch"] + 1, ih["loss"], color="C0", label="inner fit")
    axes[2].plot(h["epoch"] + 1, h["loss"], color="C2", label="refit")
    axes[2].set_ylabel("total loss (negative ELBO per label)")
    axes[3].plot(ih["epoch"] + 1, ih["lr"], color="C0", label="inner fit")
    axes[3].plot(h["epoch"] + 1, h["lr"], "--", color="C2", label="refit")
    axes[3].set_ylabel("learning rate")
    for ax in axes:
        ax.axvline(n_ep, color="k", ls=":", lw=1, label=f"chosen: {n_ep} epochs")
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    axes[0].set_yscale("symlog", linthresh=1.0)
    for ax in axes[1:3]:
        ax.set_yscale("log")
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, outdir, name)


def step4_amt24(outdir, fold="0", scheme="loso", model_cfg=DEFAULT_MODEL, tag=""):
    """One AMT24 fold with the given model config; saved under step4_run/."""
    ds = cf_train.load_data()[0]["train"]
    folds = cf_train.make_folds(ds)
    inner = cf_train.make_inner_splits(ds, folds)
    res = cf_train.train_fold(ds, cf_train.fold_indices(ds, folds[scheme][fold])[0],
                              inner[scheme][fold], model_cfg=model_cfg, name=f"{scheme}/{fold}")
    cf_train.save_fold(res, os.path.join(outdir, f"step4_run{tag}", f"fold_{scheme}_{fold}"))
    plot_loss_curves(res, outdir, f"s3_step4_loss_amt24_{scheme}_{fold}{tag}",
                     f"Step 4 — AMT24 fold {scheme}_{fold} (β = {model_cfg['beta']:g}): "
                     f"inner run with early stopping, then refit")
    return res


def step4_synthetic(outdir):
    """Trainer on Stage 2's synthetic train/test sets with Stage 2-like
    settings; scores compared with Stage 2's minimal fit."""
    from epft_up.claude_fun.algorithm import predict
    from epft_up.claude_fun.synthetic import make_train_test
    try:
        from epft_up.tests import cf_helpers
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
        import cf_helpers
    train, test = make_train_test()
    cfg = dict(cf_train.DEFAULT_TRAIN, **SYNTH_TRAIN,
               augment=cf_train.no_augmentation(cf_train.DEFAULT_TRAIN["augment"]))
    stations = train["station"].values.astype(str).tolist()
    val = cf_train.inner_split(stations, cfg["inner_val_frac"],
                               cf_train._split_seed(cfg["seed"], "synthetic", "-"))[1]
    res = cf_train.train_fold(train, np.arange(train.sizes["sample"]), val, cfg, name="synthetic")
    cf_train.save_fold(res, os.path.join(outdir, "step4_synthetic"))
    plot_loss_curves(res, outdir, "s3_step4_loss_synthetic",
                     "Step 4 — Stage 2 synthetic set (10,000), Stage 3 trainer")
    sc = cf_helpers.synthetic_scores(predict(res["model"], test, res["standardisation"]), test)
    rows = {k: [float(v) for v in sc[k]] for k in STAGE2_SYNTH}
    with open(os.path.join(outdir, "s3_step4_synthetic_scores.json"), "w") as fh:
        json.dump({"stage3": rows, "stage2": STAGE2_SYNTH, "n_epochs": res["n_epochs"]}, fh,
                  indent=1)
    print(json.dumps({"stage3": rows, "stage2": STAGE2_SYNTH, "n_epochs": res["n_epochs"]}))



def _tag(over):
    return "_".join(f"{k}={v:g}" for k, v in sorted(over.items())) or "default"


def kl_sweep_run(outdir, variants, fold="0", scheme="loso"):
    """Diagnostic: inner runs on one AMT24 fold for several model-config
    overrides (e.g. {'beta': 0.1}, {'posterior_init_std': 0.1}), all
    max_epochs (no early stop), then the predictive on the inner-validation
    stations. Writes <tag>.csv / .json under step4_kl_sweep/."""
    from epft_up.claude_fun.algorithm import predict
    ds = cf_train.load_data()[0]["train"]
    folds = cf_train.make_folds(ds)
    inner = cf_train.make_inner_splits(ds, folds)
    tr = ds.isel(sample=cf_train.fold_indices(ds, folds[scheme][fold])[0])
    st = cf_train.fit_standardisation(tr)
    fi, vi = cf_train.fold_indices(tr, inner[scheme][fold])
    cfg = dict(cf_train.DEFAULT_TRAIN, patience=10 ** 9)
    d = os.path.join(outdir, "step4_kl_sweep")
    os.makedirs(d, exist_ok=True)
    for over in variants:
        m, h, _ = cf_train.fit(tr.isel(sample=fi), st, cfg["max_epochs"], cfg,
                               dict(DEFAULT_MODEL, **over),
                               seed=cf_train.fold_seed(cfg, f"{scheme}/{fold}"),
                               ds_val=tr.isel(sample=vi))
        h.to_csv(os.path.join(d, f"{_tag(over)}.csv"), index=False)
        p = predict(m, tr.isel(sample=vi), st, T=200)
        sd = lambda c: np.sqrt(np.diagonal(p[c].values, axis1=1, axis2=2)).mean(0).tolist()  # noqa
        with open(os.path.join(d, f"{_tag(over)}.json"), "w") as fh:
            json.dump({"overrides": over, "aleatoric_sd_mean": sd("cov_aleatoric"),
                       "epistemic_sd_mean": sd("cov_epistemic")}, fh)


def early_stop_epoch(val_nll, patience):
    """Epoch count S3.3's rule would choose on a full curve (best so far,
    stop after `patience` epochs without improvement)."""
    best, since, best_ep = np.inf, 0, 0
    for i, v in enumerate(val_nll):
        best, since, best_ep = (v, 0, i + 1) if v < best else (best, since + 1, best_ep)
        if since >= patience:
            break
    return best_ep


def plot_kl_sweep(outdir):
    d = os.path.join(outdir, "step4_kl_sweep")
    runs = sorted((json.load(open(os.path.join(d, f))) for f in os.listdir(d)
                   if f.endswith(".json")), key=lambda r: _tag(r["overrides"]))
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for c, r in enumerate(runs):
        h = pd.read_csv(os.path.join(d, f"{_tag(r['overrides'])}.csv"))
        es = early_stop_epoch(h["val_nll"].values, cf_train.DEFAULT_TRAIN["patience"])
        lab = _tag(r["overrides"]).replace("posterior_init_std", "init σ")
        axes[0].plot(h["epoch"] + 1, h["nll"], color=f"C{c}", lw=0.6, label=lab)
        axes[1].plot(h["epoch"] + 1, h["val_nll"], color=f"C{c}", lw=0.6,
                     label=f"{lab}: S3.3 rule stops at {es}")
        axes[1].axvline(es, color=f"C{c}", ls=":")
        axes[2].plot(h["epoch"] + 1, h["kl"] / 1e3, color=f"C{c}", label=lab)
    axes[0].set_ylabel("inner fit: train NLL per label")
    axes[1].set_ylabel("inner validation NLL (5 stations)")
    axes[2].set_ylabel("KL(q‖p), 10³ nats")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    for ax in axes[:2]:
        ax.set_yscale("symlog", linthresh=1.0)
    fig.suptitle("Step 4 (diagnostic) — KL weight β and posterior initial σ on AMT24 fold "
                 "loso_0; inner run, 3000 epochs without stopping (default: β 1, init σ 0.01)")
    fig.tight_layout()
    _save(fig, outdir, "s3_step4_kl_sweep")
    return runs

# --- step 5 ---------------------------------------------------------------------

EARLY_STOP_WARN = 20     # folds choosing fewer epochs are flagged (S3.8: explain them)


def _fold_dirs(run_dir):
    names = [d for d in os.listdir(run_dir) if d.startswith("fold_") or d == "final"]
    key = lambda n: (n == "final", n.split("_")[1] if n != "final" else "",  # noqa: E731
                     int(n.split("_")[2]) if n != "final" else 0)
    return sorted((n for n in names if os.path.exists(os.path.join(run_dir, n, "history.csv"))),
                  key=key)


def plot_run_loss_curves(run_dir, outdir, run_id):
    """Small multiples: inner train/validation NLL and refit NLL per fold."""
    names = _fold_dirs(run_dir)
    ncol = 6
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), squeeze=False)
    summary = {}
    for ax, n in zip(axes.ravel(), names):
        ih = pd.read_csv(os.path.join(run_dir, n, "inner_history.csv"))
        h = pd.read_csv(os.path.join(run_dir, n, "history.csv"))
        ax.plot(ih["epoch"] + 1, ih["nll"], lw=0.5, color="C0")
        ax.plot(ih["epoch"] + 1, ih["val_nll"], lw=0.5, color="C1")
        ax.plot(h["epoch"] + 1, h["nll"], lw=0.5, color="C2")
        ax.axvline(len(h), color="k", ls=":", lw=1)
        bad = (not np.all(np.isfinite(h[["loss", "nll"]].values))) or len(h) < EARLY_STOP_WARN
        ax.set_title(f"{n}: {len(h)} ep" + ("  ⚠" if bad else ""), fontsize=8,
                     color="C3" if bad else "k")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.tick_params(labelsize=6)
        summary[n] = {"n_epochs": int(len(h)), "inner_epochs_run": int(len(ih)),
                      "finite": bool(np.all(np.isfinite(h[["loss", "nll"]].values))),
                      "final_refit_nll": float(h["nll"].iloc[-1]),
                      "best_inner_val_nll": float(ih["val_nll"].min())}
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(f"Step 5 — {run_id}: inner fit NLL (blue), inner validation NLL (orange), "
                 f"refit NLL (green), chosen epochs (dotted); ⚠ = < {EARLY_STOP_WARN} epochs "
                 "or non-finite")
    fig.tight_layout()
    _save(fig, outdir, f"s3_step5_loss_{run_id}")
    return summary


def held_out_predictions(run_dir, ds, scheme="loso"):
    """Each fold's model on its own held-out samples (a sanity look, not a metric)."""
    from epft_up.claude_fun.algorithm import load_model, predict
    folds, _ = cf_train.load_folds(run_dir)
    parts = []
    for k, held in folds[scheme].items():
        d = os.path.join(run_dir, f"fold_{scheme}_{k}")
        if not os.path.exists(os.path.join(d, "model.weights.h5")):
            continue
        idx = cf_train.fold_indices(ds, held)[1]
        p = predict(load_model(d), ds.isel(sample=idx), cf_train.load_standardisation(d), T=200)
        parts.append((idx, p["mean"].values, p["sigma"].values))
    idx = np.concatenate([a for a, _, _ in parts])
    return idx, np.concatenate([m for _, m, _ in parts]), np.concatenate([s for _, _, s in parts])


def plot_held_out_look(run_dir, ds, outdir, run_id):
    idx, mean, sd = held_out_predictions(run_dir, ds)
    ab, cen = (ds[v].values[idx] for v in ("abundance", "censored"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for k, ax in enumerate(axes):
        obs = ~cen[:, k] & np.isfinite(ab[:, k])
        y = np.log10(np.where(obs, ab[:, k], np.nan))
        ax.errorbar(y[obs], mean[obs, k], sd[obs, k], fmt="o", ms=4, color="C0", lw=0.8,
                    label="observed (±1σ total)")
        x_lo, x_hi = np.nanmin(y[obs]) - 0.3, np.nanmax(y[obs]) + 0.3
        if (~obs).any():
            # Censored truths lie below the DL, off this axis: drawn at the left edge.
            x_c = x_lo - 0.3
            ax.errorbar(np.full((~obs).sum(), x_c), mean[~obs, k], sd[~obs, k], fmt="v", ms=7,
                        color="C3", mec="k", lw=0.8,
                        label="censored (truth < DL), drawn at left edge")
            x_lo = x_c - 0.2
        y_lo = max(np.nanmin(mean[:, k] - sd[:, k]), x_lo - 3.0)
        y_hi = min(np.nanmax(mean[:, k] + sd[:, k]), x_hi + 2.0)
        ax.plot([x_lo, x_hi], [x_lo, x_hi], "k:", lw=1)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(min(y_lo, x_lo), max(y_hi, x_hi))
        ax.set_xlabel(f"observed {TAXON_LABELS[k]}, log10 cells mL⁻¹")
        ax.set_ylabel("predicted (held-out fold model)")
        ax.legend(fontsize=7)
    fig.suptitle(f"Step 5 — {run_id}, LOSO: each station predicted by the model that did not "
                 "see it (sanity check, not a metric; Stage 4 evaluates)")
    fig.tight_layout()
    _save(fig, outdir, f"s3_step5_held_out_{run_id}")


def step5(outdir, run_id):
    run_dir = os.path.join(cf_train.runs_root(), run_id)
    summary = plot_run_loss_curves(run_dir, outdir, run_id)
    if run_id == "main":
        plot_held_out_look(run_dir, cf_train.load_data()[0]["train"], outdir, run_id)
    flagged = {n: v for n, v in summary.items()
               if v["n_epochs"] < EARLY_STOP_WARN or not v["finite"]}
    with open(os.path.join(outdir, f"s3_step5_summary_{run_id}.json"), "w") as fh:
        json.dump({"folds": summary, "flagged": flagged}, fh, indent=1)
    eps = [v["n_epochs"] for v in summary.values()]
    print(f"{run_id}: {len(summary)} folds; epochs median {np.median(eps):.0f} "
          f"(min {min(eps)}, max {max(eps)}); flagged: {list(flagged) or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--run", default="main", help="step 5: run_id (see train.RUNS)")
    ap.add_argument("--synthetic", action="store_true",
                    help="step 4 only: the synthetic check (about 1 h on one CPU core)")
    args = ap.parse_args()
    outdir = args.outdir or os.path.join(derived_root(DEFAULT_PIPELINE), "reports", "stage3")
    os.makedirs(outdir, exist_ok=True)
    if args.step == 5:
        step5(outdir, args.run)
    elif args.step == 4:
        step4_synthetic(outdir) if args.synthetic else step4_amt24(outdir)
    else:
        {1: step1, 2: step2, 3: step3}[args.step](outdir)


if __name__ == "__main__":
    main()
