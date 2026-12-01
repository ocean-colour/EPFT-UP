"""Three-species synthetic data for degeneracy tests (Billy, after Stage 2).

The continuum is S2.9's background + bump (no 545 nm dip). Three species
multiply it, and their labels fill the three A4.1 taxon slots
(pro -> A, syn -> B, peuk -> C):

A  absorption line, as in astronomy: factor exp(-tau), tau = W * Voigt(lambda -
   lambda_A; b, gamma), Voigt area-normalised, so W (nm) is the equivalent
   width in the weak-line limit (column density x cross-section). Centroid,
   Gaussian width b and damping gamma = a*b vary. Saturated lines put W and b
   on a degeneracy ridge (curve of growth): a real degeneracy.
   Label A = 3 + log10(W / 1 nm).
B  windowed sinusoid: factor 1 + m * exp(-(l - l_B)^2 / 2 s^2) * cos(2 pi (l -
   l_B) / P + phase). Its Fourier transform is a Gaussian centred at 1/P; the
   abundance is encoded by that centre (the period). Amplitude m and phase
   are nuisances (invariances to learn). Label B = 3 + 1.2 log(P/P_min) /
   log(P_max/P_min).
C  two Gaussian "nutrient" dips (1 - d1 G1)(1 - d2 G2); the abundance depends
   only on x = log10(d1/d2) through a cubic, mildly non-monotonic near the
   ends. The overall nutrient level d2 is a nuisance. Label C = f(x).

Layouts: "separate" puts the species in different spectral regions; "blended"
overlaps them around 560 nm. Labels get the same correlated 0.15 dex noise as
S2.9; nothing is censored.
"""
import numpy as np
from scipy.special import voigt_profile

from epft_up.claude_fun.synthetic import (DEFAULT_SYNTH, _assemble, _metadata, draw_band_masks,
                                          draw_parameters, label_noise_cov, master_grid,
                                          sigma_floor, spectrum_model)
from epft_up.claude_fun.pipeline import provenance
from epft_up.claude_fun.contract import check_contract

LAYOUTS = {
    "separate": {"A_center_nm": 575.0, "B_center_nm": 440.0, "C_centers_nm": (500.0, 530.0)},
    "blended": {"A_center_nm": 560.0, "B_center_nm": 560.0, "C_centers_nm": (545.0, 575.0)},
}

DEFAULT_SPECIES = {
    "layout": "separate",
    # A: log10 W (nm) uniform; with b = 3-8 nm the peak optical depth runs
    # from ~0.03 (linear, near-invisible) to ~5 (saturated).
    "A_logW_range": (-0.5, 1.8),
    "A_b_range_nm": (3.0, 8.0),          # Gaussian sigma; narrower than the bump (sweep A)
    "A_damping_range": (0.0, 0.3),       # Lorentz gamma = a * b
    "A_shift_nm": 8.0,                   # centroid uniform within +-8 nm of the layout centre
    # B: period range (>= 12 nm: below 2 x 5 nm grid spacing it aliases),
    # envelope sigma, modulation amplitude range (>= 5 %, sweep D).
    "B_period_range_nm": (12.0, 36.0),
    "B_envelope_nm": 20.0,
    "B_amp_range": (0.05, 0.15),
    # C: Gaussian sigma of each nutrient dip; d2 log-uniform; x = log10(d1/d2)
    # uniform; label f(x) = c0 + c1 x + c3 x^3 (turning points at x = +-0.47).
    "C_sigma_nm": 6.0,
    "C_d2_range": (0.08, 0.35),
    "C_x_range": (-0.6, 0.6),
    "C_poly": (3.5, 1.6, 0.0, -2.4),
    "C_d_max": 0.9,
}


def species_config(layout="separate", **overrides):
    """Inputs: layout name; overrides. Outputs: DEFAULT_SPECIES-like dict with
    the layout's centres filled in."""
    cfg = dict(DEFAULT_SPECIES, layout=layout, **LAYOUTS[layout])
    cfg.update(overrides)
    return cfg


def draw_species(n, rng, cfg):
    """Per-sample species parameters. Inputs: n; numpy Generator; cfg.
    Outputs: dict of (n,) arrays."""
    u = lambda r: rng.uniform(*r, size=n)  # noqa: E731
    b = u(cfg["A_b_range_nm"])
    logP = rng.uniform(*np.log(cfg["B_period_range_nm"]), size=n)
    log_d2 = rng.uniform(*np.log10(cfg["C_d2_range"]), size=n)
    x = u(cfg["C_x_range"])
    return {"A_logW": u(cfg["A_logW_range"]), "A_b": b, "A_gamma": b * u(cfg["A_damping_range"]),
            "A_center": cfg["A_center_nm"] + rng.uniform(-1, 1, n) * cfg["A_shift_nm"],
            "B_period": np.exp(logP), "B_amp": u(cfg["B_amp_range"]),
            "B_phase": rng.uniform(0, 2 * np.pi, n),
            "C_d1": np.minimum(10.0 ** (log_d2 + x), cfg["C_d_max"]), "C_d2": 10.0 ** log_d2,
            "C_x": x}


def factor_A(wl, s):
    """exp(-tau_A). Inputs: wl (w,); species dict. Outputs: (n, w)."""
    lam = np.asarray(wl, float)[None, :]
    phi = voigt_profile(lam - s["A_center"][:, None], s["A_b"][:, None], s["A_gamma"][:, None])
    return np.exp(-(10.0 ** s["A_logW"])[:, None] * phi)


def factor_B(wl, s, cfg):
    lam = np.asarray(wl, float)[None, :]
    env = np.exp(-(lam - cfg["B_center_nm"]) ** 2 / (2 * cfg["B_envelope_nm"] ** 2))
    osc = np.cos(2 * np.pi * (lam - cfg["B_center_nm"]) / s["B_period"][:, None]
                 + s["B_phase"][:, None])
    return 1.0 + s["B_amp"][:, None] * env * osc


def factor_C(wl, s, cfg):
    lam = np.asarray(wl, float)[None, :]
    c1, c2 = cfg["C_centers_nm"]
    g = lambda c: np.exp(-(lam - c) ** 2 / (2 * cfg["C_sigma_nm"] ** 2))  # noqa: E731
    return (1 - s["C_d1"][:, None] * g(c1)) * (1 - s["C_d2"][:, None] * g(c2))


def species_factor(wl, s, cfg):
    """Product of the three species factors. Outputs: (n, w)."""
    return factor_A(wl, s) * factor_B(wl, s, cfg) * factor_C(wl, s, cfg)


def species_labels(s, cfg):
    """Noise-free labels (n, 3): A, B, C in the pro, syn, peuk slots."""
    pmin, pmax = cfg["B_period_range_nm"]
    a = 3.0 + s["A_logW"]
    b = 3.0 + 1.2 * np.log(s["B_period"] / pmin) / np.log(pmax / pmin)
    c = np.polyval(list(cfg["C_poly"])[::-1], np.log10(s["C_d1"] / s["C_d2"]))
    return np.stack([a, b, c], axis=1)


def make_species_synthetic(n, seed, config=None):
    """Three-species synthetic dataset in the A4.1 schema.
    Inputs: n; seed; config (species_config). Outputs: Dataset passing
    check_contract, with truth_log10, label_log10, rrs_clean and the species
    parameters (sp_*) as extras."""
    cfg = species_config() if config is None else dict(config)
    base = dict(DEFAULT_SYNTH, d_range=(0.0, 0.0))
    rng_p, rng_g, rng_s, rng_l, rng_x = (np.random.default_rng(s)
                                         for s in np.random.SeedSequence(seed).spawn(5))
    p = draw_parameters(n, rng_p, base)
    p["d"] = np.zeros(n)
    grid = draw_band_masks(n, rng_g, base)
    sp = draw_species(n, rng_x, cfg)
    wl = master_grid(base)
    clean = spectrum_model(wl, p, base) * species_factor(wl, sp, cfg)
    rrs = clean + rng_s.standard_normal(clean.shape) * sigma_floor(clean)
    mask = grid["mask"]
    spec = {k: np.where(mask, v, np.nan) for k, v in
            {"rrs": rrs, "sigma_rrs": sigma_floor(rrs), "rrs_clean": clean}.items()}
    truth = species_labels(sp, cfg)
    y = truth + rng_l.multivariate_normal(np.zeros(3), label_noise_cov(base), size=n)
    lab = {"abundance": 10.0 ** y, "censored": np.zeros((n, 3), bool),
           "dl": np.full((n, 3), np.nan), "n_events": np.full((n, 3), np.nan)}
    ds = _assemble(spec, lab, _metadata(n, seed, base), p, grid, truth, y, base)
    for k, v in sp.items():
        ds[f"sp_{k}"] = ("sample", v)
    ds.attrs["provenance"] = provenance({"species": cfg, "n": n, "seed": seed}, [],
                                        hash_files=False)
    ds.attrs["taxon_meaning"] = "pro -> species A, syn -> species B, peuk -> species C"
    check_contract(ds)
    return ds


def oracle_posterior_A(ds, cfg, idx, n_logW=93, n_b=26, n_c=33, n_a=4, half_window_nm=40.0):
    """Degeneracy-aware oracle for species A: the exact posterior of log10 W
    on a grid over (log W, b, centroid, damping), with the continuum and
    species B and C known, the sample's own bands and sigma_rrs, Gaussian
    noise and the generating (uniform) priors. Inputs: ds; cfg; idx (sample
    indices); grid sizes; half window around the layout centre (nm).
    Outputs: dict of (len(idx),) arrays: mean, sd (dex) of label A."""
    wl_all = ds["wavelength"].values
    gW = np.linspace(*cfg["A_logW_range"], n_logW)
    gb = np.linspace(*cfg["A_b_range_nm"], n_b)
    gc = cfg["A_center_nm"] + np.linspace(-1, 1, n_c) * cfg["A_shift_nm"]
    ga = np.linspace(*cfg["A_damping_range"], n_a)
    out_m, out_s = [], []
    for i in idx:
        row = ds.isel(sample=int(i))
        ok = np.isfinite(row["rrs"].values) & (np.abs(wl_all - cfg["A_center_nm"]) <= half_window_nm)
        wl, r, sig = wl_all[ok], row["rrs"].values[ok], row["sigma_rrs"].values[ok]
        # Everything except species A, from the stored truth.
        a_true = factor_A(wl, {k: np.array([row[f"sp_{k}"].item()]) for k in
                               ("A_logW", "A_b", "A_gamma", "A_center")})[0]
        other = row["rrs_clean"].values[ok] / a_true
        B, Cc, A_ = np.meshgrid(gb, gc, ga, indexing="ij")
        phi = voigt_profile(wl[None, :] - Cc.reshape(-1, 1), B.reshape(-1, 1),
                            (A_ * B).reshape(-1, 1))                        # (G, w)
        logL = np.empty((n_logW, phi.shape[0]))
        for j, lw in enumerate(gW):
            model = other[None, :] * np.exp(-(10.0 ** lw) * phi)
            logL[j] = -0.5 * (((r[None, :] - model) / sig[None, :]) ** 2).sum(axis=1)
        post = np.exp(logL - logL.max()).sum(axis=1)
        post /= post.sum()
        m = (post * gW).sum()
        out_m.append(3.0 + m)
        out_s.append(np.sqrt((post * (gW - m) ** 2).sum()))
    return {"mean": np.array(out_m), "sd": np.array(out_s)}
