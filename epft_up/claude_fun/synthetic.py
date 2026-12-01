"""Synthetic spectra-label datasets in the A4.1 schema (cf_design.md, S2.9).

Labels depend on the spectra in known ways, so every model property in Stage 2
can be checked against a right answer:

- Pro  = 4.5 + 1.0*log10(Rrs(443)/Rrs(555)) + 0.04*(SST - 20)  (band ratio + SST)
- Syn  = 3.0 + 2.0*d                                           (545 nm dip only)
  (d up to 0.6 and slope 2, not S2.9's 0.3 and 4: Billy, Stage 2 checkpoint 5,
  option 1. Same Syn label range; the dip is twice as deep, so it rises above
  the spectral noise. With d <= 0.3 even an oracle knowing every other
  parameter reaches only RMSE 0.181 dex against the noisy labels.)
- Peuk = 2.5 + 1.5*log10(c / 1e-3)                              (absolute brightness)
  (coefficient 1.5, not S2.9's 0.5: Billy, Stage 2 checkpoint 3; at 0.5 the
  Peuk signal, 0.095 dex, is below the 0.15 dex noise, and a model that
  normalised each spectrum would still meet RMSE <= 0.18)

Owned by Stage 2. The sigma floor is Stage 1's ``pipeline.sigma_rrs`` (one
implementation), called with no bin spread and no glint term.
"""
import numpy as np
import pandas as pd
import xarray as xr

from epft_up.claude_fun.contract import TAXA, check_contract
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, provenance, sigma_rrs

DEFAULT_SYNTH = {
    # Grid (S2.9): per sample, a regular spacing from this set over 400-700 nm.
    "wl_range_nm": (400.0, 700.0),
    "spacings_nm": (2.0, 2.5, 3.5, 5.0),
    # Grid start (Stage 2 Q1): the first band sits at 400 + k*offset_quantum_nm,
    # k drawn uniformly so the start lies in [400, 400 + spacing). Quantised so
    # all grids fall on one 0.5 nm master grid (601 wavelengths): A4.1 stores a
    # single shared wavelength coordinate, and continuous offsets would make it
    # one column per sample. 0.5 nm covers AMT24 (400.5) and Brewin (400.0)
    # starts. "zero" puts every grid start at 400 nm.
    "grid_offset": "random",
    "offset_quantum_nm": 0.5,
    # S2.9: 0-30 % of each sample's bands dropped at random.
    "drop_frac_max": 0.3,
    # Spectrum (S2.9): (background + bump) * dip + eps * sigma_floor.
    "c_range": (2e-3, 10e-3),          # background amplitude at 400 nm, sr-1
    "L_range_nm": (60.0, 200.0),       # background e-folding length
    "g_range": (0.0, 2e-3),            # bump amplitude, sr-1
    "lg_range_nm": (480.0, 570.0),     # bump centre
    "bump_sigma_nm": 30.0,
    # Fractional dip depth and Syn slope. Deviation from S2.9 (d <= 0.3,
    # Syn = 3 + 4d), approved by Billy at Stage 2 checkpoint 5 (option 1):
    # deeper dip, same width and Syn label range (3.0-4.2). Oracle-best Syn
    # RMSE against noisy labels: 0.159 dex (0.181 with d <= 0.3).
    "d_range": (0.0, 0.6),
    "syn_coef": 2.0,
    "dip_center_nm": 545.0,
    "dip_sigma_nm": 8.5,
    # Dip shape, peak normalised to 1 (feature-sweep experiment, Billy, after
    # checkpoint 7). "gauss" is S2.9's dip; the others are only used by
    # scripts/stage2_feature_sweeps.py:
    #   "tilted": sigma dip_tilt_sigmas_nm[0] below the centre, [1] above;
    #   "double": Gaussians at dip_double_centers_nm, sigma dip_double_sigma_nm,
    #             the second scaled by dip_double_ratio (1 = equal).
    "dip_shape": "gauss",
    "dip_tilt_sigmas_nm": (5.0, 12.0),
    "dip_double_centers_nm": (535.0, 555.0),
    "dip_double_sigma_nm": 5.0,
    "dip_double_ratio": 1.0,
    "spectral_noise": True,
    # Exploratory data-vs-noise experiment (Billy, after checkpoint 7): the
    # spectral noise and the reported sigma_rrs are both multiplied by k.
    # Default 1 leaves the S2.9 data unchanged; the noise draws are the same
    # for any k, so k only rescales them.
    "noise_scale": 1.0,
    "sst_range_c": (5.0, 30.0),
    # Labels (S2.9), log10 cells mL-1, built from noise-free quantities.
    "label_noise": True,
    "label_noise_dex": 0.15,
    "label_corr": (0.5, -0.3, 0.2),    # rho(pro,syn), rho(pro,peuk), rho(syn,peuk)
    # Peuk slope on log10(c / 1e-3). Deviation from S2.9 (0.5), approved by
    # Billy at Stage 2 checkpoint 3: signal 0.28 dex instead of 0.095 dex, so
    # the RMSE criterion separates a correct model (<= 0.18) from the best
    # per-spectrum normaliser (0.27) and a constant predictor (0.32).
    "peuk_coef": 1.5,
    # Censoring (S2.9; Stage 2 Q2): Pro below the 5th percentile of the noisy
    # label. The threshold comes from one fixed-seed reference draw, so train
    # and test (separate calls) share one detection limit.
    "censor_quantile": 0.05,
    "censor_reference_n": 200_000,
    "censor_reference_seed": 20261116,
    # Stage 2 Q5: fraction of label entries set missing (NaN). Tests only.
    "missing_frac": 0.0,
    # Default sizes and seeds (S2.9).
    # n_train 10,000, not S2.9's 2000: Billy, Stage 2 checkpoint 5 (option C).
    # With 2000 (1600 fitted) the encoder began memorising label noise before
    # it learned the 545 nm dip (Syn RMSE 0.27 dex after early stopping).
    "n_train": 10000, "n_test": 500, "seed_train": 1, "seed_test": 2,
    # Placeholder metadata (Stage 2 Q4); lat/lon are NaN.
    "time0": "2000-01-01T00:00:00",
    "cruise": "SYN",
}


def master_grid(cfg):
    """Inputs: cfg. Outputs: (w,) wavelengths, nm: the 0.5 nm grid every
    synthetic band lies on (400-700 nm inclusive, 601 values by default)."""
    lo, hi = cfg["wl_range_nm"]
    q = cfg["offset_quantum_nm"]
    return lo + q * np.arange(int(round((hi - lo) / q)) + 1)


def draw_parameters(n, rng, cfg):
    """Draw the per-sample spectral parameters and SST, all uniform (S2.9).
    Inputs: n, numpy Generator, cfg. Outputs: dict of (n,) arrays
    c, L, g, lambda_g, d, sst."""
    keys = {"c": "c_range", "L": "L_range_nm", "g": "g_range",
            "lambda_g": "lg_range_nm", "d": "d_range", "sst": "sst_range_c"}
    return {k: rng.uniform(*cfg[r], size=n) for k, r in keys.items()}


def dip_profile(wl, cfg):
    """Dip shape G(lambda), peak ~1, for cfg['dip_shape'] (see DEFAULT_SYNTH).
    Inputs: wl (any shape) nm; cfg. Outputs: array like wl."""
    lam = np.asarray(wl, float)
    gauss = lambda c, s: np.exp(-(lam - c) ** 2 / (2 * s ** 2))  # noqa: E731
    shape, c = cfg.get("dip_shape", "gauss"), cfg["dip_center_nm"]
    if shape == "gauss":
        return gauss(c, cfg["dip_sigma_nm"])
    if shape == "tilted":
        lo, hi = cfg["dip_tilt_sigmas_nm"]
        return np.where(lam < c, gauss(c, lo), gauss(c, hi))
    if shape == "double":
        (c1, c2), s = cfg["dip_double_centers_nm"], cfg["dip_double_sigma_nm"]
        return gauss(c1, s) + cfg["dip_double_ratio"] * gauss(c2, s)
    raise ValueError(f"dip_shape {shape!r}")


def spectrum_model(wl, p, cfg):
    """Noise-free Rrs: (c*exp(-(l-400)/L) + g*Gauss(l; lambda_g, 30)) times
    (1 - d*G(l)), G = dip_profile (S2.9: Gauss(l; 545, 8.5)), peaking at 1.
    Inputs: wl (w,) nm; p (draw_parameters dict, (n,) arrays); cfg.
    Outputs: (n, w) Rrs, sr-1."""
    lam = np.asarray(wl, float)[None, :]
    col = {k: np.asarray(v, float)[:, None] for k, v in p.items()}
    background = col["c"] * np.exp(-(lam - 400.0) / col["L"])
    bump = col["g"] * np.exp(-(lam - col["lambda_g"]) ** 2 / (2 * cfg["bump_sigma_nm"] ** 2))
    dip = 1.0 - col["d"] * dip_profile(lam, cfg)
    return (background + bump) * dip


def true_labels(p, cfg):
    """S2.9 label formulas on noise-free quantities (Rrs evaluated on the
    continuous function at exactly 443 and 555 nm, whatever the grid).
    Inputs: p (draw_parameters dict); cfg. Outputs: (n, 3) log10 cells mL-1,
    columns pro, syn, peuk."""
    r443, r555 = spectrum_model([443.0, 555.0], p, cfg).T
    pro = 4.5 + 1.0 * np.log10(r443 / r555) + 0.04 * (p["sst"] - 20.0)
    syn = 3.0 + cfg["syn_coef"] * p["d"]
    peuk = 2.5 + cfg["peuk_coef"] * np.log10(p["c"] / 1e-3)
    return np.stack([pro, syn, peuk], axis=1)


def label_noise_cov(cfg):
    """Inputs: cfg. Outputs: (3, 3) label-noise covariance, dex^2."""
    r12, r13, r23 = cfg["label_corr"]
    corr = np.array([[1.0, r12, r13], [r12, 1.0, r23], [r13, r23, 1.0]])
    s = cfg["label_noise_dex"]
    return s * s * corr


def noisy_labels(truth, rng, cfg):
    """Inputs: truth (n, 3) log10; numpy Generator; cfg. Outputs: (n, 3)
    truth plus joint Gaussian noise (or truth unchanged if label_noise off)."""
    if not cfg["label_noise"]:
        return truth.copy()
    eps = rng.multivariate_normal(np.zeros(3), label_noise_cov(cfg), size=len(truth))
    return truth + eps


def censor_threshold_log10(cfg):
    """Pro censoring threshold = log10 detection limit: the censor_quantile of
    noisy Pro labels in a fixed-seed reference draw (same for every call).
    Inputs: cfg. Outputs: float, log10 cells mL-1."""
    ss = np.random.SeedSequence(cfg["censor_reference_seed"])
    rng_p, rng_l = (np.random.default_rng(s) for s in ss.spawn(2))
    p = draw_parameters(cfg["censor_reference_n"], rng_p, cfg)
    y = noisy_labels(true_labels(p, cfg), rng_l, cfg)
    return float(np.quantile(y[:, 0], cfg["censor_quantile"]))


def draw_band_masks(n, rng, cfg):
    """Per-sample regular grid on the master grid, then random band dropout.
    Inputs: n; numpy Generator; cfg. Outputs: dict with 'mask' (n, w) bool
    (True = band present), 'spacing' (n,) nm, 'start' (n,) nm,
    'drop_frac' (n,) fraction of that grid's bands dropped."""
    master = master_grid(cfg)
    q = cfg["offset_quantum_nm"]
    mask = np.zeros((n, master.size), bool)
    spacing = rng.choice(np.asarray(cfg["spacings_nm"], float), size=n)
    start, drop = np.empty(n), rng.uniform(0.0, cfg["drop_frac_max"], size=n)
    for i in range(n):
        step = int(round(spacing[i] / q))
        if not np.isclose(step * q, spacing[i]):
            raise ValueError(f"spacing {spacing[i]} nm is not a multiple of {q} nm")
        k0 = rng.integers(step) if cfg["grid_offset"] == "random" else 0
        idx = np.arange(k0, master.size, step)
        n_drop = int(np.floor(drop[i] * idx.size))
        keep = np.sort(rng.choice(idx, size=idx.size - n_drop, replace=False))
        mask[i, keep], start[i] = True, master[k0]
    return {"mask": mask, "spacing": spacing, "start": start, "drop_frac": drop}


def sigma_floor(rrs):
    """Stage 1's S1.3 floor via pipeline.sigma_rrs with no bin spread and no
    glint term. Inputs: rrs array, sr-1. Outputs: floor, same shape, sr-1."""
    return sigma_rrs(rrs, 0.0, np.nan, DEFAULT_PIPELINE)[1]


def synth_spectra(p, mask, rng, cfg):
    """Rrs and sigma_Rrs on each sample's bands (NaN elsewhere).
    Noise is k * eps * sigma_floor(clean Rrs), eps ~ N(0, 1) independent per
    band; sigma_rrs is k times the floor of the noisy Rrs, as Stage 1 computes
    it from the measured spectrum (Stage 2 Q3). k = cfg['noise_scale'].
    Inputs: p; mask (n, w); numpy Generator; cfg.
    Outputs: dict of (n, w) arrays 'rrs', 'sigma_rrs', 'rrs_clean'."""
    clean = spectrum_model(master_grid(cfg), p, cfg)
    eps = rng.standard_normal(clean.shape) if cfg["spectral_noise"] else 0.0
    k = cfg.get("noise_scale", 1.0)
    rrs = clean + k * eps * sigma_floor(clean)
    out = {"rrs": rrs, "sigma_rrs": k * sigma_floor(rrs), "rrs_clean": clean}
    return {k: np.where(mask, v, np.nan) for k, v in out.items()}


def label_fields(y, thr, rng, cfg):
    """A4.1 label variables from noisy log10 labels.
    Pro below thr is censored: abundance 0, censored True. dl is 10**thr for
    Pro, NaN for Syn and Peuk (no detection limit simulated). n_events NaN
    (no analysed volume, so no counting noise). A missing_frac of entries
    become missing: abundance NaN, censored False, as in the transfer set.
    Inputs: y (n, 3) log10; thr (log10 DL); numpy Generator; cfg.
    Outputs: dict of (n, 3) 'abundance', 'censored', 'dl', 'n_events'."""
    n = len(y)
    abundance = 10.0 ** y
    censored = np.zeros((n, 3), bool)
    censored[:, 0] = y[:, 0] < thr
    abundance[censored] = 0.0
    missing = rng.uniform(size=(n, 3)) < cfg["missing_frac"]
    abundance[missing], censored[missing] = np.nan, False
    dl = np.full((n, 3), np.nan)
    dl[:, 0] = 10.0 ** thr
    return {"abundance": abundance, "censored": censored, "dl": dl,
            "n_events": np.full((n, 3), np.nan)}


def _metadata(n, seed, cfg):
    """Placeholder A4.1 metadata (Stage 2 Q4): hourly times from time0,
    NaN positions, one station per sample (unique across seeds), cruise SYN.
    Inputs: n, seed, cfg. Outputs: dict of (n,) arrays."""
    time = (pd.Timestamp(cfg["time0"]) + pd.to_timedelta(np.arange(n), "h")).values
    return {"time": time, "lat": np.full(n, np.nan), "lon": np.full(n, np.nan),
            "station": np.array([f"syn{seed}_{i:05d}" for i in range(n)]),
            "cruise": np.full(n, cfg["cruise"])}


def _assemble(spec, lab, meta, p, grid, truth, y, cfg):
    """Build the A4.1 Dataset plus synthetic-only extras (truth_*, param_*,
    grid_*). Inputs: outputs of the helpers above; cfg. Outputs: Dataset
    (provenance not yet attached)."""
    sw, st, s = ("sample", "wavelength"), ("sample", "taxon"), ("sample",)
    v = {
        "rrs": (sw, spec["rrs"], {"units": "sr-1"}),
        "sigma_rrs": (sw, spec["sigma_rrs"], {"units": "sr-1"}),
        "sst": (s, p["sst"], {"units": "degC"}),
        "abundance": (st, lab["abundance"], {"units": "cells mL-1"}),
        "censored": (st, lab["censored"], {"units": "1"}),
        "dl": (st, lab["dl"], {"units": "cells mL-1"}),
        "n_events": (st, lab["n_events"], {"units": "1"}),
        "lat": (s, meta["lat"], {"units": "degrees_north"}),
        "lon": (s, meta["lon"], {"units": "degrees_east"}),
        "time": (s, meta["time"]), "station": (s, meta["station"]),
        "cruise": (s, meta["cruise"]),
        # Synthetic-only extras (contract allows extra variables).
        "rrs_clean": (sw, spec["rrs_clean"], {"units": "sr-1"}),
        "truth_log10": (st, truth, {"units": "log10(cells mL-1)",
                                    "long_name": "noise-free S2.9 label"}),
        "label_log10": (st, y, {"units": "log10(cells mL-1)",
                                "long_name": "noisy label before censoring"}),
        "param_c": (s, p["c"], {"units": "sr-1"}),
        "param_L": (s, p["L"], {"units": "nm"}),
        "param_g": (s, p["g"], {"units": "sr-1"}),
        "param_lambda_g": (s, p["lambda_g"], {"units": "nm"}),
        "param_d": (s, p["d"], {"units": "1"}),
        "grid_spacing": (s, grid["spacing"], {"units": "nm"}),
        "grid_start": (s, grid["start"], {"units": "nm"}),
        "grid_drop_frac": (s, grid["drop_frac"], {"units": "1"}),
    }
    coords = {"wavelength": ("wavelength", master_grid(cfg), {"units": "nm"}),
              "taxon": ("taxon", list(TAXA))}
    return xr.Dataset(v, coords=coords)


def make_synthetic(n, seed, config=DEFAULT_SYNTH):
    """Synthetic spectra-label dataset in the A4.1 schema (S2.9).

    Independent random streams for parameters, grids, spectral noise and
    labels, so switching one noise source off leaves the others unchanged.
    Inputs: n (samples); seed (int); config (DEFAULT_SYNTH-like dict).
    Outputs: xarray.Dataset passing check_contract, with truth_log10
    (noise-free labels), label_log10 (noisy, before censoring), rrs_clean and
    the per-sample parameters as extras.
    """
    cfg = dict(config)
    rng_p, rng_g, rng_s, rng_l = (np.random.default_rng(s)
                                  for s in np.random.SeedSequence(seed).spawn(4))
    p = draw_parameters(n, rng_p, cfg)
    grid = draw_band_masks(n, rng_g, cfg)
    spec = synth_spectra(p, grid["mask"], rng_s, cfg)
    truth = true_labels(p, cfg)
    y = noisy_labels(truth, rng_l, cfg)
    thr = censor_threshold_log10(cfg)
    lab = label_fields(y, thr, rng_l, cfg)
    ds = _assemble(spec, lab, _metadata(n, seed, cfg), p, grid, truth, y, cfg)
    ds.attrs["provenance"] = provenance(
        {"synth": cfg, "n": n, "seed": seed, "censor_threshold_log10": thr,
         "sigma_floor": {k: DEFAULT_PIPELINE[k] for k in ("sigma_rel", "sigma_abs")}},
        [], hash_files=False)
    check_contract(ds)
    return ds


def make_train_test(config=DEFAULT_SYNTH):
    """Inputs: config. Outputs: (train, test) Datasets with S2.9 default
    sizes and seeds."""
    return (make_synthetic(config["n_train"], config["seed_train"], config),
            make_synthetic(config["n_test"], config["seed_test"], config))
