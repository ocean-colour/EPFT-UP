"""Stage 2 verification plots (cf_design.md, S2.11).

Step 3 builds the model (TensorFlow); steps 1-2 need only numpy.

Usage: python -m epft_up.claude_fun.scripts.stage2_plots --step 1 [--outdir DIR]
Default outdir: <DERIVED_ROOT>/reports/stage2/ (needs $OS_COLOR).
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
import xarray as xr  # noqa: E402

from epft_up.claude_fun.algorithm import (DEFAULT_MODEL, build_model,  # noqa: E402
                                          corr_cholesky_from_z, fourier_features,
                                          fourier_periods, gaussian_nll, load_model, predict,
                                          prepare_inputs, save_model, shared_correlation,
                                          token_feature_names)
from epft_up.claude_fun.attribution import (DEFAULT_ATTR, completeness_error,  # noqa: E402
                                            mean_spectrum, model_integrated_gradients,
                                            model_occlusion, binned_density,
                                            pooling_attention)
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root  # noqa: E402
from epft_up.claude_fun.synthetic import (DEFAULT_SYNTH, censor_threshold_log10,  # noqa: E402
                                          make_synthetic, make_train_test, master_grid,
                                          spectrum_model)

try:  # the minimal fit lives with the tests (S2.1); works with or without tests/__init__.py
    from epft_up.tests import cf_helpers  # noqa: E402
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
    import cf_helpers  # noqa: E402

TAXON_LABELS = ("Prochlorococcus", "Synechococcus", "picoeukaryotes")


def _save(fig, outdir, name):
    path = os.path.join(outdir, f"{name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def _pick(ds, spacing, deep):
    """Index of the first sample with this spacing and a deep (d > 0.5) or
    shallow (d < 0.05) dip."""
    d = ds.param_d.values
    ok = (ds.grid_spacing.values == spacing) & ((d > 0.5) if deep else (d < 0.05))
    return int(np.flatnonzero(ok)[0])


def plot_example_spectra(ds, outdir):
    """One panel per grid spacing: a deep-dip and a shallow-dip sample, bands
    as points with +-sigma, the noise-free function as a line."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    fine = master_grid(DEFAULT_SYNTH)
    for ax, s in zip(axes.flat, DEFAULT_SYNTH["spacings_nm"]):
        for deep, col in ((True, "C3"), (False, "C0")):
            i = _pick(ds, s, deep)
            row = ds.isel(sample=i)
            ok = np.isfinite(row.rrs.values)
            wl = ds.wavelength.values[ok]
            p = {k: np.array([row[f"param_{k}"].item()]) for k in ("c", "L", "g", "lambda_g", "d")}
            ax.plot(fine, 1e3 * spectrum_model(fine, p, DEFAULT_SYNTH)[0], color=col, lw=1)
            ax.errorbar(wl, 1e3 * row.rrs.values[ok], yerr=1e3 * row.sigma_rrs.values[ok],
                        fmt=".", ms=3, color=col, elinewidth=0.6,
                        label=f"d={p['d'][0]:.2f}, start {row.grid_start.item():.1f} nm, "
                              f"{ok.sum()} bands")
        ax.axvspan(545 - 8.5, 545 + 8.5, color="0.9", zorder=0)
        for lam in (443, 555):
            ax.axvline(lam, color="0.6", ls=":", lw=0.8)
        ax.set_title(f"spacing {s} nm (grey: 545 ± 8.5 nm dip; dotted: 443, 555 nm)",
                     fontsize=9)
        ax.set_ylabel("Rrs (10⁻³ sr⁻¹)")
        ax.legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("wavelength (nm)")
    fig.suptitle("Synthetic spectra (train set): points = bands ± σ_Rrs, line = noise-free")
    _save(fig, outdir, "s2_step1_example_spectra")


def plot_label_histograms(train, test, outdir):
    """Noisy labels per taxon (observed only), train and test, the noise-free
    truth as an outline, and the Pro detection limit."""
    thr = censor_threshold_log10(DEFAULT_SYNTH)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, ax in enumerate(axes):
        y_all = np.concatenate([train.label_log10.values[:, k], test.label_log10.values[:, k]])
        bins = np.linspace(y_all.min() - 0.05, y_all.max() + 0.05, 40)
        for ds, name, col in ((train, "train", "C0"), (test, "test", "C1")):
            obs = ~ds.censored.values[:, k]
            ax.hist(ds.label_log10.values[obs, k], bins, density=True, alpha=0.5,
                    color=col, label=f"{name} observed (n={obs.sum()})")
        ax.hist(train.truth_log10.values[:, k], bins, density=True, histtype="step",
                color="k", label="train noise-free truth")
        if k == 0:
            ax.axvline(thr, color="C3", label=f"DL {thr:.2f} "
                       f"(censored train {train.censored.values[:, 0].mean():.1%}, "
                       f"test {test.censored.values[:, 0].mean():.1%})")
        ax.set_title(TAXON_LABELS[k])
        ax.set_xlabel("log10(cells mL⁻¹)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("density")
    _save(fig, outdir, "s2_step1_label_histograms")


def _corr_panel(ax, m, title):
    im = ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(3), ("Pro", "Syn", "Peuk"))
    ax.set_yticks(range(3), ("Pro", "Syn", "Peuk"))
    ax.set_title(title, fontsize=9)
    return im


def plot_correlation(train, outdir):
    """Specified label-noise correlation, empirical noise correlation in the
    train set, and the total label correlation (signal + noise)."""
    r12, r13, r23 = DEFAULT_SYNTH["label_corr"]
    spec = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1]])
    res = (train.label_log10 - train.truth_log10).values
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    _corr_panel(axes[0], spec, "true noise correlation (S2.9)")
    _corr_panel(axes[1], np.corrcoef(res.T), f"empirical noise correlation, train (n={train.sizes['sample']})")
    im = _corr_panel(axes[2], np.corrcoef(train.label_log10.values.T),
                     "total label correlation, train\n(not what the model's R learns)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="correlation")
    _save(fig, outdir, "s2_step1_correlation")


def step1(outdir):
    train, test = make_train_test()
    plot_example_spectra(train, outdir)
    plot_label_histograms(train, test, outdir)
    plot_correlation(train, outdir)


def _standardisation(train):
    """Minimal standardisation for plots: same definition as cf_helpers."""
    lo, hi = DEFAULT_MODEL["wl_range_nm"]
    wl = train.wavelength.values
    return {"s_R": float(np.nanmedian(train.rrs.values[:, (wl >= lo) & (wl <= hi)])),
            "sst_mean": float(train.sst.mean()), "sst_std": float(train.sst.std())}


def plot_fourier_features(outdir):
    """All 32 lambda features against wavelength (heatmap, 300-800 nm), and
    the 16 sines over the model range as offset lines."""
    wl = np.arange(300.0, 800.01, 0.25)
    f, periods = fourier_features(wl), fourier_periods()
    lo, hi = DEFAULT_MODEL["wl_range_nm"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    im = axes[0].imshow(f.T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                        extent=(wl[0], wl[-1], 31.5, -0.5), interpolation="nearest")
    for x in (lo, hi):
        axes[0].axvline(x, color="k", lw=1)
    axes[0].set_yticks(range(32), [f"{'sin' if k < 16 else 'cos'} {periods[k % 16]:.0f}"
                                   for k in range(32)], fontsize=6)
    axes[0].set_xlabel("wavelength (nm)")
    axes[0].set_title("32 λ features (rows: function, period in nm); black: model range", fontsize=9)
    fig.colorbar(im, ax=axes[0], label="feature value")
    inr = (wl >= lo) & (wl <= hi)
    for k, P in enumerate(periods):
        axes[1].plot(wl[inr], f[inr, k] + 2.5 * k, lw=0.8, color=f"C{k % 10}")
        axes[1].text(hi + 3, 2.5 * k, f"P = {P:.1f} nm", fontsize=7, va="center")
    axes[1].set_yticks([])
    axes[1].set_xlim(lo, hi + 45)
    axes[1].set_xlabel("wavelength (nm)")
    axes[1].set_title("sin(2π(λ − 300 nm)/P) over the model range, offset per period", fontsize=9)
    _save(fig, outdir, "s2_step2_fourier_features")


def _token_panels(fig, gs, r, tok, mask, wl, title):
    """One row of gs (columns: r u, Fourier, mask, Fourier colourbar, spacer,
    r/u colourbar): token features with padding shown grey."""
    pad = ~mask[:, None]
    ax_s, ax_f, ax_m, cax_f, cax_s = (fig.add_subplot(gs[r, j]) for j in (0, 1, 2, 3, 5))
    cm_s, cm_f = plt.get_cmap("viridis").copy(), plt.get_cmap("RdBu_r").copy()
    cm_s.set_bad("0.75"), cm_f.set_bad("0.75")
    im_s = ax_s.imshow(np.ma.masked_where(np.repeat(pad, 2, 1), tok[:, :2]), aspect="auto",
                       cmap=cm_s, interpolation="nearest")
    im_f = ax_f.imshow(np.ma.masked_where(np.repeat(pad, 32, 1), tok[:, 2:]), aspect="auto",
                       cmap=cm_f, vmin=-1, vmax=1, interpolation="nearest")
    ax_m.imshow(mask[:, None], aspect="auto", cmap="Greys", vmin=0, vmax=1,
                interpolation="nearest")
    names = token_feature_names()
    ax_s.set_xticks([0, 1], names[:2])
    ax_f.set_xticks(range(0, 32, 4), [n.replace("_P", " ") for n in names[2::4]],
                    rotation=60, fontsize=6)
    ax_m.set_xticks([0], ["mask"])
    ticks = np.arange(0, len(mask), 10)
    ax_s.set_yticks(ticks, [f"{wl[t]:.1f}" if mask[t] else "pad" for t in ticks], fontsize=7)
    ax_s.set_ylabel("token (λ, nm)")
    ax_f.set_yticks([]), ax_m.set_yticks([])
    ax_f.set_title(title, fontsize=9)
    fig.colorbar(im_s, cax=cax_s, label="r = Rrs/s_R, u = σ/s_R")
    fig.colorbar(im_f, cax=cax_f, label="Fourier feature")


def plot_token_matrix(train, test, outdir):
    """Token features for one 5 nm spectrum with dropped bands, alone and
    after padding into a 16-spectrum batch; plus the batch mask."""
    batch = test.isel(sample=slice(0, 16))
    x = prepare_inputs(batch, _standardisation(train))
    i = int(np.flatnonzero(batch.grid_spacing.values == 5.0)[0])
    k = int(x["mask"][i].sum())
    fig = plt.figure(figsize=(13, 12))
    gs = fig.add_gridspec(3, 6, width_ratios=[2.5, 32, 1, 0.5, 2.5, 0.5],
                          height_ratios=[k, x["mask"].shape[1], 40], hspace=0.35, wspace=0.25)
    row = batch.isel(sample=i)
    _token_panels(fig, gs, 0, x["tokens"][i, :k], x["mask"][i, :k], x["wavelength"][i, :k],
                  f"before padding: test sample {i}, spacing 5 nm, start "
                  f"{row.grid_start.item():.1f} nm, {k} tokens "
                  f"({row.grid_drop_frac.item():.0%} of bands dropped)")
    _token_panels(fig, gs, 1, x["tokens"][i], x["mask"][i], x["wavelength"][i],
                  f"after padding into a batch of 16: T = {x['mask'].shape[1]} (grey = padding, "
                  "zeros in the tensor)")
    ax = fig.add_subplot(gs[2, 0:3])
    ax.imshow(x["mask"], aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xlabel("token slot")
    ax.set_ylabel("sample in batch")
    ax.set_title("batch mask (black = real token); tokens per sample: "
                 + ", ".join(str(n) for n in x["mask"].sum(axis=1)), fontsize=8)
    _save(fig, outdir, "s2_step2_token_matrix")


def step2(outdir):
    train, test = make_train_test()
    plot_fourier_features(outdir)
    plot_token_matrix(train, test, outdir)


ARCH_ROWS = [  # (layer name or None, label, output shape, part)
    (None, "inputs: tokens (B, T, 34), mask (B, T), SST (B, 1)", "", "in"),
    ("token_mlp_1", "token MLP: Dense 34→64, GELU", "(B, T, 64)", "enc"),
    ("token_mlp_2", "token MLP: Dense 64→64", "(B, T, 64)", "enc"),
    ("block_0", "transformer block 1: pre-LN, MHA 4×16, FFN 128, dropout 0.1", "(B, T, 64)", "enc"),
    ("block_1", "transformer block 2: same", "(B, T, 64)", "enc"),
    ("final_ln", "final LayerNorm", "(B, T, 64)", "enc"),
    ("pool", "seed-query attention pooling (masked)", "h: (B, 64)", "enc"),
    ("h_sst", "concatenate standardised SST", "(B, 65)", "head"),
    ("head_0", "variational dense 65→64, GELU (LRT)", "(B, 64)", "head"),
    ("head_1", "variational dense 64→64, GELU (LRT)", "(B, 64)", "head"),
    ("head_out", "variational dense 64→6: μ (3), s (3)", "(B, 6)", "head"),
    ("corr_z", "shared z: 3 variational parameters (no input)", "(B, 3)", "head"),
    ("gauss", "σ = softplus(s) + 0.01; R from tanh(z) partial corr.", "μ,σ (B,3); L_R (B,3,3)", "out"),
]


def plot_architecture(outdir):
    """Block diagram with output shapes and parameter counts from the built
    model (default config, corr_mode shared)."""
    model = build_model()
    n = {l.name: l.count_params() for l in model.layers}
    colours = {"in": "0.9", "enc": "#cfe2f3", "head": "#f9d9c3", "out": "#d9ead3"}
    fig, ax = plt.subplots(figsize=(10, 11))
    for i, (name, label, shape, part) in enumerate(ARCH_ROWS):
        y = len(ARCH_ROWS) - i
        ax.add_patch(plt.Rectangle((0.05, y - 0.38), 0.62, 0.76, fc=colours[part], ec="k", lw=0.8))
        ax.text(0.07, y, label, va="center", fontsize=8.5)
        ax.text(0.69, y, shape, va="center", fontsize=8, family="monospace")
        if name is not None:
            ax.text(0.98, y, f"{n[name]:,}", va="center", ha="right", fontsize=8.5)
        if i:
            ax.annotate("", (0.36, y + 0.38), (0.36, y + 0.62),
                        arrowprops={"arrowstyle": "->", "lw": 0.8})
    enc = sum(n[r[0]] for r in ARCH_ROWS if r[3] == "enc" and r[0])
    head = sum(n[r[0]] for r in ARCH_ROWS if r[3] == "head" and r[0])
    ax.text(0.70, len(ARCH_ROWS) + 0.9, "output shape", fontsize=9, weight="bold")
    ax.text(0.98, len(ARCH_ROWS) + 0.9, "parameters", fontsize=9, weight="bold", ha="right")
    ax.text(0.05, -0.2, f"encoder (deterministic): {enc:,} parameters.  Bayesian head: {head:,} "
            f"(= mean and ρ per weight, i.e. {(head - 4) // 2:,} weights, plus 4 sampling "
            "flags).\nTotal "
            f"{model.count_params():,}. B = batch, T = tokens (padded).", fontsize=8.5)
    ax.set_xlim(0, 1), ax.set_ylim(-0.6, len(ARCH_ROWS) + 1.3), ax.axis("off")
    ax.set_title("Claude Fun model (DEFAULT_MODEL, corr_mode = shared)")
    _save(fig, outdir, "s2_step3_architecture")


def plot_random_z_correlations(outdir):
    """R from random z (wide normal plus extreme values): smallest
    eigenvalue after float32 rounding, coverage of the valid region, and
    example matrices."""
    rng = np.random.default_rng(3)
    z = np.concatenate([3 * rng.standard_normal((10000, 3)),
                        rng.choice([-100.0, 100.0], (500, 3)),
                        rng.uniform(-100, 100, (500, 3))]).astype(np.float32)
    L = np.asarray(corr_cholesky_from_z(z, DEFAULT_MODEL["rho_max"]), np.float64)
    R = (L @ L.transpose(0, 2, 1)).astype(np.float32).astype(np.float64)
    eig = np.linalg.eigvalsh(R).min(axis=1)
    fig = plt.figure(figsize=(14, 4.2))
    ax = fig.add_subplot(1, 4, 1)
    ax.hist(np.log10(eig), 60, color="C0")
    ax.set_xlabel("log10 smallest eigenvalue of R (float32)")
    ax.set_ylabel("count")
    ax.set_title(f"{len(z):,} random z: all > 0 ({(eig > 0).mean():.0%});\n"
                 f"minimum {eig.min():.1e}", fontsize=9)
    ax = fig.add_subplot(1, 4, 2)
    sc = ax.scatter(R[:, 0, 1], R[:, 0, 2], c=R[:, 1, 2], s=2, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xlabel("R(Pro, Syn)"), ax.set_ylabel("R(Pro, Peuk)")
    ax.set_title("off-diagonals fill the valid region", fontsize=9)
    fig.colorbar(sc, ax=ax, label="R(Syn, Peuk)")
    picks = [int(np.argmin(eig)), 10000, 10600]
    for j, i in enumerate(picks):
        ax = fig.add_subplot(1, 6, 4 + j)
        ax.imshow(R[i], vmin=-1, vmax=1, cmap="RdBu_r")
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{R[i, a, b]:+.3f}", ha="center", va="center", fontsize=7)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"z = ({z[i, 0]:.0f}, {z[i, 1]:.0f}, {z[i, 2]:.0f})\n"
                     f"min eig {eig[i]:.1e}", fontsize=8)
    _save(fig, outdir, "s2_step3_random_z_corr")


def step3(outdir):
    plot_architecture(outdir)
    plot_random_z_correlations(outdir)


def _nll_case(mu_pro, rho, sigma=(1.0, 0.7, 1.0), y_syn=0.5, t_pro=-1.0, obs_peuk=False):
    """One sample: Syn observed (y_syn), Pro censored at t_pro, Peuk missing
    (or observed at 0). Returns (model NLL array over mu_pro, out, lab)."""
    n = len(mu_pro)
    z = np.zeros((n, 3), np.float32)
    z[:, 0] = np.arctanh(rho / DEFAULT_MODEL["rho_max"])
    out = {"mu": np.stack([mu_pro, np.zeros(n), np.zeros(n)], 1),
           "sigma": np.tile(sigma, (n, 1)),
           "corr_chol": np.asarray(corr_cholesky_from_z(z, DEFAULT_MODEL["rho_max"]), float)}
    lab = {"y": np.tile([0.0, y_syn, 0.0], (n, 1)),
           "obs": np.tile([0.0, 1.0, float(obs_peuk)], (n, 1)),
           "cen": np.tile([1.0, 0.0, 0.0], (n, 1)), "thr": np.tile([t_pro, 0, 0], (n, 1)),
           "count_var": np.zeros((n, 3)), "valid": np.ones(n)}
    tf_ = {k: np.asarray(v, np.float32) for k, v in out.items()}
    return np.asarray(gaussian_nll(tf_, {k: np.asarray(v, np.float32) for k, v in lab.items()})), out, lab


def _quad_nll(out, lab, i):
    """Reference: -log of the joint density of the observed taxa integrated
    over the censored Pro below its threshold (scipy quad, float64). The
    integrand is rescaled by its maximum on the interval, so the far tail
    does not underflow."""
    from scipy import integrate, stats
    L, D = out["corr_chol"][i], np.diag(out["sigma"][i])
    S, mu = D @ L @ L.T @ D, out["mu"][i]
    O = list(np.flatnonzero(lab["obs"][i] > 0))
    idx = O + [0]
    joint = stats.multivariate_normal(mu[idx], S[np.ix_(idx, idx)])
    yO, t = lab["y"][i, O], lab["thr"][i, 0]
    lo = min(t, mu[0]) - 40 * out["sigma"][i, 0]
    shift = max(joint.logpdf(np.r_[yO, yc]) for yc in np.linspace(lo, t, 2001))
    val, _ = integrate.quad(lambda yc: np.exp(joint.logpdf(np.r_[yO, yc]) - shift), lo, t,
                            epsabs=0, epsrel=1e-12, limit=400)
    return -(np.log(val) + shift)


def plot_censored_term(outdir):
    """Censored-sample NLL against the predicted Pro mean: model (lines) and
    numerical integration (points), for several Pro-Syn correlations; right:
    far below the threshold, where log Phi needs its asymptotic branch."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    mu = np.linspace(-4, 4, 161)
    for j, rho in enumerate((-0.8, 0.0, 0.5, 0.95)):
        nll, out, lab = _nll_case(mu, rho)
        axes[0].plot(mu, nll, color=f"C{j}", label=f"ρ(Pro, Syn) = {rho:+.2f}")
        k = np.arange(0, 161, 10)
        axes[0].plot(mu[k], [_quad_nll(out, lab, i) for i in k], "o", ms=4, mfc="none",
                     color=f"C{j}")
    axes[0].axvline(-1.0, color="0.5", ls=":", lw=1)
    axes[0].set_xlabel("predicted μ_Pro (standardised)")
    axes[0].set_ylabel("NLL of the sample")
    axes[0].set_title("Pro censored at t = −1 (dotted), Syn observed at +0.5, Peuk missing;\n"
                      "lines: model, circles: numerical integration", fontsize=9)
    axes[0].legend(fontsize=8)
    mu = np.linspace(-1, 40, 165)
    nll, out, lab = _nll_case(mu, 0.5, obs_peuk=True)
    k = np.arange(0, 165, 8)
    ref = np.array([_quad_nll(out, lab, i) for i in k])
    axes[1].plot(mu, nll, color="C2", label="model (float32)")
    axes[1].plot(mu[k], ref, "o", ms=4, mfc="none", color="k", label="numerical integration")
    # (t - m)/s = -10 with m = mu + rho (sigma_P/sigma_S)(y_S - 0), s = sqrt(1 - rho^2)
    axes[1].axvline(-1 - 0.5 / 0.7 * 0.5 + 10 * np.sqrt(1 - 0.25), color="0.5", ls="--", lw=1,
                    label="log Φ switches to asymptotic series")
    axes[1].set_xlabel("predicted μ_Pro (standardised)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"far tail, ρ = 0.5, Peuk observed: max |model − integration| = "
                      f"{np.max(np.abs(nll[k] - ref) / np.maximum(1, ref)):.1e} (relative)",
                      fontsize=9)
    axes[1].legend(fontsize=8)
    _save(fig, outdir, "s2_step4_censored_term")


def plot_diag_nll(outdir):
    """corr_mode diag: joint NLL against the sum of univariate NLLs (scipy),
    over random outputs and label patterns."""
    from scipy import stats
    rng = np.random.default_rng(7)
    n = 3000
    mu, sigma = rng.normal(0, 1, (n, 3)), rng.uniform(0.2, 2.0, (n, 3))
    obs = rng.uniform(size=(n, 3)) < 0.7
    cen = np.zeros((n, 3), bool)
    k, pick = rng.integers(0, 3, n), rng.uniform(size=n) < 0.4
    cen[pick, k[pick]] = True
    obs[cen] = False
    y, thr = rng.normal(0, 1.5, (n, 3)) * obs, rng.normal(0, 1.5, (n, 3)) * cen
    cv = rng.uniform(0, 0.3, (n, 3)) ** 2 * obs
    out = {"mu": mu, "sigma": sigma, "corr_chol": np.broadcast_to(np.eye(3), (n, 3, 3))}
    lab = {"y": y, "obs": obs, "cen": cen, "thr": thr, "count_var": cv, "valid": np.ones(n)}
    f32 = lambda d: {a: np.asarray(b, np.float32) for a, b in d.items()}  # noqa: E731
    joint = np.asarray(gaussian_nll(f32(out), f32(lab)), float)
    uni = (-stats.norm.logpdf(y, mu, np.sqrt(sigma ** 2 + cv)) * obs
           - stats.norm.logcdf(thr, mu, sigma) * cen).sum(axis=1)
    groups = {"all observed": obs.all(1), "with missing": ~obs.all(1) & ~cen.any(1),
              "with censored": cen.any(1)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for j, (name, g) in enumerate(groups.items()):
        axes[0].plot(uni[g], joint[g], ".", ms=3, color=f"C{j}", label=f"{name} ({g.sum()})")
    lim = [min(uni.min(), joint.min()), max(uni.max(), joint.max())]
    axes[0].plot(lim, lim, "k-", lw=0.7)
    axes[0].set_xlabel("sum of univariate NLLs (scipy, float64)")
    axes[0].set_ylabel("joint NLL, corr_mode = diag (model, float32)")
    axes[0].legend(fontsize=8)
    axes[1].hist(joint - uni, 80, color="C0")
    axes[1].set_xlabel("joint − sum of univariate")
    axes[1].set_title(f"max |difference| = {np.abs(joint - uni).max():.1e}", fontsize=9)
    _save(fig, outdir, "s2_step4_diag_nll")


def step4(outdir):
    plot_censored_term(outdir)
    plot_diag_nll(outdir)


def _ood_set():
    """Test-set spectra with the background amplitude c times 5 (S2.11)."""
    cfg = dict(DEFAULT_SYNTH, c_range=tuple(5 * c for c in DEFAULT_SYNTH["c_range"]))
    return make_synthetic(DEFAULT_SYNTH["n_test"], DEFAULT_SYNTH["seed_test"], cfg)


def step5_run(outdir, refit=False):
    """Minimal fit on the synthetic train set (cached in outdir/step5_run),
    then predictions (T = 200) on the test and out-of-range sets.
    Outputs: model, history, standardisation, train, test, pred, pred_ood, ood."""
    run = os.path.join(outdir, "step5_run")
    train, test = make_train_test()
    fit_ds, val_ds = cf_helpers.split_train_val(train, cf_helpers.DEFAULT_FIT["val_frac"])
    st = cf_helpers.fit_standardisation(fit_ds)
    if refit or not os.path.exists(os.path.join(run, "model.weights.h5")):
        model = build_model()
        trace = []
        hist = cf_helpers.fit(model, fit_ds, st, val_ds=val_ds, verbose=True, val_trace=trace)
        save_model(model, run)
        np.savez_compressed(os.path.join(run, "val_trace.npz"), mu=np.stack(trace),
                            station=val_ds["station"].values)
        with open(os.path.join(run, "fit.json"), "w") as fh:
            json.dump({"history": hist, "standardisation": st,
                       "settings": cf_helpers.DEFAULT_FIT}, fh)
    model = load_model(run)
    with open(os.path.join(run, "fit.json")) as fh:
        hist = json.load(fh)["history"]
    ood = _ood_set()
    return (model, hist, st, train, test, predict(model, test, st), predict(model, ood, st), ood)


def plot_training_curve(hist, outdir):
    e = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, lab in (("loss", "loss (negative ELBO)"), ("nll", "mean NLL, training (one draw)"),
                   ("kl_term", "β KL / N"), ("val_nll", "validation NLL (posterior mean)")):
        if k in hist[0]:
            ax.plot(e, [h[k] for h in hist], label=lab)
    if "val_nll" in hist[0]:
        b = int(np.argmin([h["val_nll"] for h in hist]))
        ax.axvline(b, color="0.5", ls=":", label=f"best epoch {b} (weights kept)")
    ax.set_xlabel("epoch"), ax.set_ylabel("per label (nats)")
    ax.set_ylim(0, None)
    ax.set_title("minimal fit on synthetic data: 80 % fitted, 20 % for early stopping, "
                 "no augmentation", fontsize=9)
    ax.legend()
    _save(fig, outdir, "s2_step5_training_curve")


def plot_convergence_by_taxon(hist, outdir):
    """Per-taxon validation RMSE and marginal NLL against epoch (posterior-mean
    weights), and each taxon's progress as a fraction of its total
    improvement. Needs a fit logged with per-taxon scores."""
    e = np.array([h["epoch"] for h in hist])
    rmse = np.array([h["val_rmse"] for h in hist])
    nll = np.array([h["val_nll_taxon"] for h in hist])
    best = int(np.argmin([h["val_nll"] for h in hist]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for k in range(3):
        r = rmse[:, k]
        prog = (r[0] - r) / max(r[0] - r.min(), 1e-12)
        e90 = int(e[np.argmax(prog >= 0.9)])
        axes[0].plot(e, r, color=f"C{k}", label=f"{TAXON_LABELS[k]} (min {r.min():.3f})")
        axes[1].plot(e, prog, color=f"C{k}", label=f"{TAXON_LABELS[k]}: 90 % by epoch {e90}")
        axes[2].plot(e, nll[:, k], color=f"C{k}", label=TAXON_LABELS[k])
    axes[0].axhline(0.15, color="k", ls="--", lw=0.8, label="label noise 0.15")
    axes[0].axhline(0.159, color="C1", ls=":", lw=1, label="Syn oracle bound 0.159")
    axes[0].set_ylabel("validation RMSE (dex)")
    axes[1].set_ylabel("fraction of total RMSE improvement")
    axes[1].axhline(0.9, color="0.6", lw=0.8)
    axes[2].set_ylabel("validation marginal NLL (log10 units)")
    for ax in axes:
        ax.axvline(best, color="0.5", ls=":", lw=1)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    fig.suptitle(f"Per-taxon convergence on the validation set (posterior-mean weights; "
                 f"dotted: best epoch {best}, weights kept)", fontsize=10)
    _save(fig, outdir, "s2_step5_convergence_by_taxon")


def plot_syn_recovery_by_input_error(trace_path, train, hist, outdir):
    """How fast Syn is recovered (error against the noise-free truth, on the
    validation set, posterior-mean weights) for spectra grouped into
    quartiles of two input-difficulty measures: the median relative input
    error sigma/|Rrs|, and the oracle Syn uncertainty (dip signal against
    noise on the sample's own bands)."""
    _, val_ds = cf_helpers.split_train_val(train, cf_helpers.DEFAULT_FIT["val_frac"])
    tr = np.load(trace_path, allow_pickle=True)
    if not np.array_equal(tr["station"], val_ds["station"].values):
        raise ValueError("val_trace.npz does not match this validation split")
    err = np.abs(tr["mu"][:, :, 1] - val_ds["truth_log10"].values[None, :, 1])   # (E, n)
    e = np.arange(err.shape[0])
    best = int(np.argmin([h["val_nll"] for h in hist]))
    measures = (("median relative input error σ/|Rrs|", cf_helpers.median_relative_input_error(val_ds)),
                ("oracle Syn uncertainty (dex)", cf_helpers.syn_oracle_sd(val_ds)))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for r, (name, m) in enumerate(measures):
        q = np.quantile(m, [0, 0.25, 0.5, 0.75, 1])
        grp = np.clip(np.searchsorted(q, m, side="right") - 1, 0, 3)
        for g in range(4):
            rm = np.sqrt((err[:, grp == g] ** 2).mean(axis=1))
            prog = (rm[0] - rm) / max(rm[0] - rm.min(), 1e-12)
            e90 = int(e[np.argmax(prog >= 0.9)])
            axes[r, 0].plot(e, rm, color=plt.cm.viridis(g / 3),
                            label=f"Q{g + 1}: {q[g]:.3g}–{q[g + 1]:.3g}; 90 % by epoch {e90}; "
                                  f"at best {rm[best]:.3f}")
        axes[r, 0].axvline(best, color="0.5", ls=":", lw=1)
        axes[r, 0].set_xlabel("epoch"), axes[r, 0].set_ylabel("Syn RMSE vs truth (dex)")
        axes[r, 0].set_title(f"quartiles of {name}", fontsize=9)
        axes[r, 0].legend(fontsize=7)
        ax = axes[r, 1]
        ax.scatter(m, err[best], s=3, alpha=0.4, color="C1")
        edges = np.quantile(m, np.linspace(0, 1, 11))
        mid = np.sqrt(edges[1:] * edges[:-1])
        med = [np.sqrt(np.mean(err[best][(m >= a) & (m <= b)] ** 2))
               for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(mid, med, "k-o", ms=3, label="RMSE per decile")
        if r == 1:
            ax.plot(np.sort(m), np.sort(m), color="C3", ls="--", lw=1, label="oracle (1:1)")
        ax.set_xscale("log")
        ax.set_xlabel(name), ax.set_ylabel(f"|Syn error| at best epoch {best} (dex)")
        rho = np.corrcoef(np.log(m), err[best])[0, 1]
        ax.set_title(f"per spectrum (n = {len(m)}); corr(log measure, |error|) = {rho:.2f}",
                     fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Syn recovery vs input difficulty (validation set, noise-free truth)", fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    _save(fig, outdir, "s2_step5_syn_vs_input_error")


def plot_pred_vs_true(pred, test, sc, outdir):
    """Predicted mean ± σ_total against the noisy observed label; censored Pro
    shown at the detection limit."""
    y = cf_helpers.observed_log10(test)
    thr = censor_threshold_log10(DEFAULT_SYNTH)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for k, ax in enumerate(axes):
        ok = np.isfinite(y[:, k])
        m, sd = pred["mean"].values[:, k], pred["sigma"].values[:, k]
        ax.errorbar(y[ok, k], m[ok], yerr=sd[ok], fmt=".", ms=3, elinewidth=0.3, alpha=0.6,
                    color="C0", label="observed (±1 σ_total)")
        if k == 0:
            cen = test.censored.values[:, 0]
            ax.plot(np.full(cen.sum(), thr), m[cen], "v", color="C3", ms=4,
                    label=f"censored ({cen.sum()}), at DL")
        lim = [np.nanmin(y[:, k]) - 0.1, np.nanmax(y[:, k]) + 0.1]
        ax.plot(lim, lim, "k-", lw=0.7)
        ax.set_title(f"{TAXON_LABELS[k]}: RMSE {sc['rmse'][k]:.3f} dex (vs noise-free "
                     f"{sc['rmse_truth'][k]:.3f})", fontsize=9)
        ax.set_xlabel("label, log10(cells mL⁻¹)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("predicted mean, log10(cells mL⁻¹)")
    _save(fig, outdir, "s2_step5_pred_vs_true")


def plot_coverage(pred, test, sc, outdir):
    """Calibration: fraction of labels inside the central interval of each
    nominal level, and standardised residuals against N(0, 1)."""
    from scipy import stats
    y = cf_helpers.observed_log10(test)
    z = (y - pred["mean"].values) / pred["sigma"].values
    levels = np.linspace(0.05, 0.99, 60)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for k in range(3):
        zk = np.abs(z[np.isfinite(z[:, k]), k])
        emp = [(zk <= stats.norm.ppf(0.5 + p / 2)).mean() for p in levels]
        axes[0].plot(levels, emp, color=f"C{k}", label=f"{TAXON_LABELS[k]}: 68 % → "
                     f"{sc['cov68'][k]:.1%}, 95 % → {sc['cov95'][k]:.1%}")
        axes[1].hist(z[np.isfinite(z[:, k]), k], np.linspace(-4, 4, 41), density=True,
                     histtype="step", color=f"C{k}", label=TAXON_LABELS[k])
    axes[0].plot([0, 1], [0, 1], "k-", lw=0.7)
    for p in (0.6827, 0.9545):
        axes[0].add_patch(plt.Rectangle((p - 0.005, p - 0.05), 0.01, 0.1, color="0.6"))
    axes[0].set_xlabel("nominal coverage"), axes[0].set_ylabel("empirical coverage (test set)")
    axes[0].set_title("grey bars: ±5 pp around 68 % and 95 % (S2.12)", fontsize=9)
    axes[0].legend(fontsize=7)
    g = np.linspace(-4, 4, 200)
    axes[1].plot(g, stats.norm.pdf(g), "k--", lw=1, label="N(0, 1)")
    axes[1].set_xlabel("(label − mean) / σ_total"), axes[1].legend(fontsize=7)
    _save(fig, outdir, "s2_step5_coverage")


def plot_learned_correlation(model, pred, outdir):
    r12, r13, r23 = DEFAULT_SYNTH["label_corr"]
    true = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1]])
    ale = pred["cov_aleatoric"].values
    sd = np.sqrt(np.diagonal(ale, axis1=1, axis2=2))
    mean_corr = (ale / (sd[:, :, None] * sd[:, None, :])).mean(axis=0)
    learned = shared_correlation(model)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    _corr_panel(axes[0], true, "true noise correlation (S2.9)")
    _corr_panel(axes[1], learned, "learned shared R (posterior-mean z)")
    im = _corr_panel(axes[2], mean_corr, "correlation of the aleatoric covariance\n"
                     "(test-set mean, over weight draws)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="correlation")
    d = learned[[0, 0, 1], [1, 2, 2]] - true[[0, 0, 1], [1, 2, 2]]
    fig.suptitle(f"learned − true: Pro–Syn {d[0]:+.3f}, Pro–Peuk {d[1]:+.3f}, "
                 f"Syn–Peuk {d[2]:+.3f} (criterion ±0.1)", fontsize=9, y=1.02)
    _save(fig, outdir, "s2_step5_correlation")


def plot_aleatoric_sigma(pred, sc, outdir):
    ale = np.sqrt(np.diagonal(pred["cov_aleatoric"].values, axis1=1, axis2=2))
    epi = np.sqrt(np.diagonal(pred["cov_epistemic"].values, axis1=1, axis2=2))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    bins = np.linspace(0, max(0.3, ale.max(), epi.max()), 50)
    for k, ax in enumerate(axes):
        ax.axvspan(0.12, 0.18, color="0.9", label="0.15 ± 20 %")
        ax.hist(ale[:, k], bins, color="C0", alpha=0.7, label=f"aleatoric (mean {sc['aleatoric_sigma'][k]:.3f})")
        ax.hist(epi[:, k], bins, color="C1", alpha=0.7, label=f"epistemic (median {np.median(epi[:, k]):.3f})")
        ax.axvline(0.15, color="k", lw=1)
        ax.set_title(TAXON_LABELS[k]), ax.set_xlabel("σ (dex)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("test samples")
    _save(fig, outdir, "s2_step5_aleatoric_sigma")


def plot_epistemic_ood(pred, pred_ood, outdir):
    epi = np.diagonal(pred["cov_epistemic"].values, axis1=1, axis2=2)
    epo = np.diagonal(pred_ood["cov_epistemic"].values, axis1=1, axis2=2)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    bins = np.logspace(np.log10(min(epi.min(), epo.min())), np.log10(max(epi.max(), epo.max())), 50)
    for k, ax in enumerate(axes):
        r = np.median(epo[:, k]) / np.median(epi[:, k])
        ax.hist(epi[:, k], bins, alpha=0.6, color="C0", label="in range (test)")
        ax.hist(epo[:, k], bins, alpha=0.6, color="C3", label="c × 5 (out of range)")
        ax.set_xscale("log"), ax.set_xlabel("epistemic variance (dex²)")
        ax.set_title(f"{TAXON_LABELS[k]}: median ratio {r:.1f} (criterion ≥ 2)", fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("samples")
    _save(fig, outdir, "s2_step5_epistemic_ood")


def step5(outdir):
    model, hist, st, train, test, pred, pred_ood, ood = step5_run(outdir)
    sc, sc_ood = cf_helpers.synthetic_scores(pred, test), cf_helpers.synthetic_scores(pred_ood, ood)
    plot_training_curve(hist, outdir)
    if "val_rmse" in hist[0]:
        plot_convergence_by_taxon(hist, outdir)
    trace_path = os.path.join(outdir, "step5_run", "val_trace.npz")
    if os.path.exists(trace_path):
        plot_syn_recovery_by_input_error(trace_path, train, hist, outdir)
    plot_pred_vs_true(pred, test, sc, outdir)
    plot_coverage(pred, test, sc, outdir)
    plot_learned_correlation(model, pred, outdir)
    plot_aleatoric_sigma(pred, sc, outdir)
    plot_epistemic_ood(pred, pred_ood, outdir)
    R = shared_correlation(model)
    summary = {k: np.asarray(v).tolist() for k, v in sc.items()}
    summary["learned_corr"] = R[[0, 0, 1], [1, 2, 2]].tolist()
    summary["epistemic_ratio_ood"] = (sc_ood["epistemic_var_median"]
                                      / sc["epistemic_var_median"]).tolist()
    with open(os.path.join(outdir, "s2_step5_scores.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


TRUTH_MARKS = {0: ("lines", (443.0, 555.0)), 1: ("band", (545.0 - 8.5, 545.0 + 8.5)),
               2: ("none", ())}


def _mark_truth(ax, k):
    kind, v = TRUTH_MARKS[k]
    if kind == "lines":
        for lam in v:
            ax.axvline(lam, color="k", ls=":", lw=1)
    elif kind == "band":
        ax.axvspan(*v, color="0.85", zorder=0)


def _load_step5(outdir):
    """The fitted model and its standardisation from step 5 (no refit)."""
    run = os.path.join(outdir, "step5_run")
    if not os.path.exists(os.path.join(run, "model.weights.h5")):
        raise SystemExit(f"no fitted model in {run}: run --step 5 first")
    with open(os.path.join(run, "fit.json")) as fh:
        st = json.load(fh)["standardisation"]
    return load_model(run), st


def plot_occlusion(occ, occ_rand, outdir):
    """Mean |delta mu| and mean delta NLL per window, trained vs randomised
    model; the S2.12 Syn criterion is the arg-max window of mean |delta mu|."""
    c = occ["window"].values
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True)
    rows = (("trained: mean |Δμ| (dex)", occ, "dmu"), ("trained: mean ΔNLL (nats)", occ, "dnll"),
            ("randomised model: mean |Δμ| (dex)", occ_rand, "dmu"))
    for r, (lab, o, var) in enumerate(rows):
        for k in range(3):
            ax = axes[r, k]
            v = o[var].values[:, :, k]
            m = np.nanmean(np.abs(v) if var == "dmu" else v, axis=1)
            se = np.nanstd(np.abs(v) if var == "dmu" else v, axis=1) / np.sqrt(np.isfinite(v).sum(1))
            _mark_truth(ax, k)
            ax.fill_between(c, m - 2 * se, m + 2 * se, color=f"C{k}", alpha=0.25, lw=0)
            ax.plot(c, m, color=f"C{k}")
            if r == 0:
                ax.set_title(f"{TAXON_LABELS[k]}: max at {c[np.argmax(m)]:.0f} nm", fontsize=9)
            if k == 0:
                ax.set_ylabel(lab, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("window centre (nm), 10 nm wide")
    fig.suptitle("Band-window occlusion on the synthetic test set (band: ±2 s.e. over spectra; "
                 "dotted: 443, 555 nm; grey: 545 ± 8.5 nm dip)", fontsize=10)
    _save(fig, outdir, "s2_step6_occlusion")


def plot_ig(ig, ig_rand, outdir):
    """Integrated-gradient density per 5 nm bin: mean |density| ± sd over
    weight draws, trained vs randomised model."""
    edges = np.arange(400.0, 705.0, 5.0)
    mid = (edges[1:] + edges[:-1]) / 2
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
    for r, (lab, g) in enumerate((("trained", ig), ("randomised model", ig_rand))):
        b = binned_density(g, edges)
        for k in range(3):
            ax = axes[r, k]
            _mark_truth(ax, k)
            m, sd = b["mean_abs"][:, k], b["draw_sd"][:, k]
            ax.fill_between(mid, m - sd, m + sd, color=f"C{k}", alpha=0.25, lw=0)
            ax.plot(mid, m, color=f"C{k}")
            if r == 0:
                ax.set_title(TAXON_LABELS[k], fontsize=10)
            if k == 0:
                ax.set_ylabel(f"{lab}: mean |IG| (dex nm⁻¹)", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("wavelength (nm), 5 nm bins")
    n_s, n_d = ig.sizes["sample"], ig.sizes["draw"]
    fig.suptitle(f"Integrated gradients, baseline = training mean spectrum ({n_s} test spectra, "
                 f"{n_d} weight draws; band: ±1 sd over draws)", fontsize=10)
    _save(fig, outdir, "s2_step6_ig")


def plot_ig_completeness(ig, outdir):
    err = completeness_error(ig, floor=0.01)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(np.log10(np.maximum(err, 1e-9)), 50, color="C0")
    ax.axvline(-2, color="C3", label="1 % (S2.12)")
    ax.set_xlabel("log10 |Σ attributions − (μ(x) − μ(baseline))| / |μ(x) − μ(baseline)|")
    ax.set_ylabel("sample × taxon × draw")
    ax.set_title(f"completeness where |Δμ| ≥ 0.01 dex: max {err.max():.1e}, "
                 f"{(err < 0.01).mean():.1%} within 1 % (n = {err.size})", fontsize=9)
    ax.legend()
    _save(fig, outdir, "s2_step6_ig_completeness")


def plot_attention(model, test, st, outdir):
    """Pooling attention per token relative to uniform (weight x token count),
    per 5 nm bin. Diagnostic only (S2.7)."""
    x = prepare_inputs(test, st, model.cf_config)
    a = pooling_attention(model, x) * x["mask"].sum(axis=1, keepdims=True)
    edges = np.arange(400.0, 705.0, 5.0)
    idx = np.digitize(x["wavelength"], edges) - 1
    m = [np.mean(a[(idx == j) & x["mask"]]) for j in range(len(edges) - 1)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--", label="uniform")
    ax.axvspan(545 - 8.5, 545 + 8.5, color="0.85", zorder=0)
    ax.plot((edges[1:] + edges[:-1]) / 2, m, color="k")
    ax.set_xlabel("wavelength (nm)"), ax.set_ylabel("attention × tokens")
    ax.set_title("Seed-query pooling attention (mean over heads and test spectra): "
                 "diagnostic, not attribution", fontsize=9)
    ax.legend(fontsize=8)
    _save(fig, outdir, "s2_step6_attention")


def step6(outdir, quick=False):
    """Attribution on the step-5 model (S2.7, S2.11): occlusion on the whole
    test set, integrated gradients on attr['ig_samples'] spectra; the same for
    an untrained model with another seed (randomised-model check)."""
    model, st = _load_step5(outdir)
    train, test = make_train_test()
    fit_ds, _ = cf_helpers.split_train_val(train, cf_helpers.DEFAULT_FIT["val_frac"])
    attr = dict(DEFAULT_ATTR, **({"n_draws": 5, "ig_draws": 2, "ig_samples": 12} if quick else {}))
    rand = build_model(dict(model.cf_config, seed=12345))
    base = mean_spectrum(fit_ds)
    def cached(name, fn):
        """Each map is saved as it finishes, so an interrupted run resumes."""
        path = os.path.join(outdir, f"step6_cache_{name}{'_quick' if quick else ''}.nc")
        if os.path.exists(path):
            return xr.load_dataset(path)
        out = fn()
        out.to_netcdf(path)
        print("cached", path, flush=True)
        return out

    occ = cached("occlusion", lambda: model_occlusion(model, test, st, attr))
    occ_r = cached("occlusion_random", lambda: model_occlusion(rand, test, st, attr))
    ig = cached("ig", lambda: model_integrated_gradients(model, test, st, base, attr))
    ig_r = cached("ig_random", lambda: model_integrated_gradients(rand, test, st, base, attr))
    plot_occlusion(occ, occ_r, outdir)
    plot_ig(ig, ig_r, outdir)
    plot_ig_completeness(ig, outdir)
    plot_attention(model, test, st, outdir)
    m = np.abs(occ["dmu"].values).mean(axis=1)
    err = completeness_error(ig, floor=0.01)
    summary = {"occlusion_argmax_nm": occ["window"].values[np.argmax(m, axis=0)].tolist(),
               "syn_occlusion_max_in_530_560": bool(530 <= occ["window"].values[np.argmax(m[:, 1])] - 5
                                                    and occ["window"].values[np.argmax(m[:, 1])] + 5 <= 560),
               "ig_completeness_max": float(err.max()), "ig_completeness_n": int(err.size),
               "settings": {k: v for k, v in attr.items()}}
    with open(os.path.join(outdir, "s2_step6_scores.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="step 6 only: few draws and spectra (smoke test, not for sign-off)")
    args = ap.parse_args()
    outdir = args.outdir or os.path.join(derived_root(DEFAULT_PIPELINE), "reports", "stage2")
    os.makedirs(outdir, exist_ok=True)
    if args.step == 6:
        step6(outdir, args.quick)
    else:
        {1: step1, 2: step2, 3: step3, 4: step4, 5: step5}[args.step](outdir)


if __name__ == "__main__":
    main()
