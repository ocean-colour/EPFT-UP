"""Claude Fun training (cf_design.md, Stage 3, S3.1-S3.5). Owned by Stage 3.

Step 1: data loading and per-fold standardisation. Step 2: folds and the
early-stopping inner split. Step 3: augmentation. Step 4: the trainer
(inner early-stopping run, refit, saving runs in the A4.2 layout).

The standardisation dict fitted here is the one Stage 2's prepare_inputs,
prepare_labels and predict consume (algorithm.py docstring; A4.2):
    s_R                 float, sr-1   median Rrs over the training samples'
                                      finite bands inside the model range
    sst_mean, sst_std   float, degC   training-sample SST
    y_mean, y_std       3-lists, log10(cells mL-1), order pro, syn, peuk
It is fitted on a fold's training samples only (S3.2) and saved per fold as
standardisation.json (A4.2).
"""
import copy
import hashlib
import json
import os

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr
from scipy import optimize, stats

from epft_up.claude_fun.algorithm import (DEFAULT_MODEL, TAXA, build_model, elbo_loss,
                                          gaussian_nll, kl_weight, model_inputs, model_kl,
                                          pad_tokens, prepare_inputs, prepare_labels,
                                          save_model, set_weight_sampling, spectrum_tokens)
from epft_up.claude_fun.contract import check_contract
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root, file_sha256, sigma_rrs

DEFAULT_TRAIN = {
    # A4.1: Stage 1 files in DERIVED_ROOT (training set, transfer set).
    "train_file": "amt24_matched.nc",
    "transfer_file": "transfer_amt23_25_28.nc",
    # Step-1 choice (Billy, 2026-11-17): label mean/std per taxon from a
    # censored-normal (Tobit) maximum-likelihood fit, so censored entries
    # count as "below DL" exactly as the loss treats them (S2.4). Missing
    # entries are left out. With no censored entry it equals the plain
    # mean and population std (ddof = 0, as Stage 2's stand-in).
    "label_stats": "censored_normal",
    # S3.2 fold schemes. "loso": leave one station out. "lat": contiguous
    # latitude blocks of near-equal station count (step-2 choice: count,
    # not latitude width; np.array_split order, so with 26 stations the
    # northernmost block gets the extra station: 6/5/5/5/5).
    "n_lat_blocks": 5,
    # S3.4 augmentation: each a flag; on for training, off for evaluation.
    # Order per spectrum: replicate -> noise -> degradation -> band dropout.
    "augment": {
        # Replicate sampling: one valid member 1-min spectrum per label per
        # epoch. Step-3 PROPOSED: its sigma is S1.3's formula
        # (pipeline.sigma_rrs) with the member's Rrs and the bin's sigma_bin
        # and glint term; sigma_bin = (p84 - p16)/2 is the member spread.
        "replicate": True,
        # Rrs <- Rrs + eps * sigma, eps ~ N(0, 1). Step-3 choice (ii), Billy:
        # applied only to median spectra, never on top of a replicate draw,
        # whose sigma_bin is already the member spread (both would give ~2 sigma^2).
        "noise": True,
        # Spectral degradation (S3.4: dropout and convolution + resampling;
        # the "no spectral degradation" ablation turns both off).
        "spectral_degradation": True,
        "keep_frac": (0.3, 1.0),             # S3.4, uniform per spectrum
        "dropout_prob": 0.5,                 # step-3 PROPOSED: half the spectra keep all bands
        "fwhm_nm": (3.5, 15.0),              # S3.4, uniform per spectrum
        "spacing_nm": (2.0, 10.0),           # S3.4, uniform; random grid start
        "convolve_prob": 0.5,                # step-3 PROPOSED: half the spectra keep the native grid
        "edge": "truncate",                  # step-3 PROPOSED: kernel cut at the model range, renormalised
        "sigma_floor_after": True,           # step-3 PROPOSED: sigma = max(propagated, S1.3 floor)
    },
    # S3.3 optimiser and stopping (used from step 4).
    "optimizer": "adam",
    "learning_rate": 1e-3,
    "lr_schedule": "cosine",
    "batch_size": 16,
    "max_epochs": 3000,
    "patience": 200,
    "inner_val_frac": 0.2,          # S3.3: early-stopping split, fraction of stations
    # Step-5 PROPOSED: if the random inner split would put every censored
    # station of a taxon (in that training fold) into inner validation, it
    # is redrawn (next seed) so the inner fit sees at least one. On AMT24
    # this changes only fold lat_4 (its single censored Pro station,
    # CTDS001, was drawn into validation; the fold stopped after 5 epochs).
    "inner_keep_censored": True,
    "seed": 0,
    "ensemble_seeds": None,         # S3.3: optional 5-seed ensemble (decided at step 5)
    # Step-4 PROPOSED trainer details (design silent):
    # - every label used each epoch (last batch may be smaller), not full
    #   batches only as in Stage 2's minimal fit: with ~20 labels and batch 16,
    #   full batches only would drop 4 labels per epoch;
    # - padding to a fixed token count (>= the longest spectrum, 151 on the
    #   2 nm grid) so the compiled step is traced once;
    # - inner NLL at the posterior-mean weights, dropout off (as Stage 2);
    # - the refit reuses the inner run's schedule (cosine over max_epochs)
    #   and stops after the chosen epoch count, so it follows the same
    #   learning-rate path;
    # - the inner run and the refit both use the fold's standardisation.
    "pad_tokens": 151,
    # S3.5 SST-off ablation (step-5 PROPOSED): the stored standardisation has
    # sst_mean 0 and sst_std 1e300, so the z-scored SST is exactly 0 for every
    # sample in training and in Stage 2's predict (no model change; a constant
    # 0 input contributes nothing, also not to the LRT variance).
    "sst_off": False,
}


# --- Data loading -------------------------------------------------------------

def data_paths(cfg=DEFAULT_TRAIN, pipeline_cfg=DEFAULT_PIPELINE):
    """Inputs: cfg; pipeline_cfg (for DERIVED_ROOT). Outputs: dict
    {'train': path, 'transfer': path} of the Stage 1 files (A4.1)."""
    root = derived_root(pipeline_cfg)
    return {"train": os.path.join(root, cfg["train_file"]),
            "transfer": os.path.join(root, cfg["transfer_file"])}


def load_dataset(path):
    """Open one A4.1 file fully into memory and check the contract.
    Inputs: path. Outputs: xarray.Dataset."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    check_contract(ds)
    return ds


def load_data(cfg=DEFAULT_TRAIN, pipeline_cfg=DEFAULT_PIPELINE):
    """Load the training and transfer sets and hash them for provenance.
    Inputs: cfg; pipeline_cfg. Outputs: (dict of Datasets {'train', 'transfer'},
    dict of SHA-256 hashes keyed by file name)."""
    paths = data_paths(cfg, pipeline_cfg)
    data = {k: load_dataset(p) for k, p in paths.items()}
    hashes = {os.path.basename(p): file_sha256(p) for p in paths.values()}
    return data, hashes


# --- Standardisation (S2.2, S3.2) ------------------------------------------------

def _tobit_nll_grad(params, y_obs, y_cen):
    """Negative log-likelihood of a normal with left-censored entries, and its
    gradient, both per entry (so tolerances do not depend on the sample
    size). params = (mean, log std); y_cen are the censoring thresholds (the
    true value is below each). Constant terms are dropped."""
    m, s = params[0], np.exp(params[1])
    zo, zc = (y_obs - m) / s, (y_cen - m) / s
    log_cdf = stats.norm.logcdf(zc)
    mills = np.exp(stats.norm.logpdf(zc) - log_cdf)        # phi/Phi, stable in the tail
    nll = y_obs.size * np.log(s) + 0.5 * np.sum(zo ** 2) - np.sum(log_cdf)
    d_m = (-np.sum(zo) + np.sum(mills)) / s
    d_logs = y_obs.size - np.sum(zo ** 2) + np.sum(mills * zc)
    n = y_obs.size + y_cen.size
    return nll / n, np.array([d_m, d_logs]) / n


def censored_normal_fit(y_obs, y_cen):
    """Maximum-likelihood mean and std of a normal from observed values and
    left-censored thresholds (Tobit). Closed form when nothing is censored
    (mean, population std).
    Inputs: y_obs (k,) observed values; y_cen (c,) thresholds of censored
    entries, same units. Outputs: (mean, std) floats.
    Raises ValueError with fewer than 2 distinct observed values (no fit)."""
    y_obs, y_cen = np.asarray(y_obs, float), np.asarray(y_cen, float)
    if np.unique(y_obs).size < 2:
        raise ValueError("censored_normal_fit needs at least 2 distinct observed values")
    if y_cen.size == 0:
        return float(y_obs.mean()), float(y_obs.std())
    start = np.concatenate([y_obs, y_cen])          # thresholds as values: a sane start
    res = optimize.minimize(_tobit_nll_grad, [start.mean(), np.log(start.std())],
                            args=(y_obs, y_cen), jac=True, method="BFGS",
                            options={"gtol": 1e-9, "maxiter": 1000})
    if not np.all(np.abs(res.jac) < 1e-7):
        raise RuntimeError(f"censored-normal fit did not converge: {res.message}")
    return float(res.x[0]), float(np.exp(res.x[1]))


def label_log10(ds):
    """Observed log10 abundances and censoring thresholds per taxon.
    Inputs: ds (A4.1). Outputs: list over TAXA of (y_obs, y_cen) arrays,
    log10(cells mL-1); missing entries appear in neither."""
    ab, cen, dl = ds["abundance"].values, ds["censored"].values, ds["dl"].values
    out = []
    for k in range(len(TAXA)):
        obs = np.isfinite(ab[:, k]) & ~cen[:, k]
        out.append((np.log10(ab[obs, k]), np.log10(dl[cen[:, k], k])))
    return out


def rrs_scale(ds, model_cfg=DEFAULT_MODEL):
    """s_R: median of the (median-spectrum) Rrs over all finite bands and
    samples inside the model wavelength range (S2.2; step-1 choice: model
    range only, since bands outside it never become tokens).
    Inputs: ds (A4.1); model_cfg. Outputs: float, sr-1."""
    lo, hi = model_cfg["wl_range_nm"]
    wl = ds["wavelength"].values
    return float(np.nanmedian(ds["rrs"].values[:, (wl >= lo) & (wl <= hi)]))


def fit_standardisation(ds, model_cfg=DEFAULT_MODEL, cfg=DEFAULT_TRAIN):
    """Standardisation dict fitted on the training samples of one fold
    (S3.2: never on held-out samples; the caller passes only those).
    Inputs: ds (A4.1, training samples only); model_cfg (model range for
    s_R); cfg (label_stats). Outputs: dict with s_R, sst_mean, sst_std,
    y_mean, y_std (see module docstring)."""
    check_contract(ds)
    if cfg["label_stats"] != "censored_normal":
        raise ValueError(f"unknown label_stats {cfg['label_stats']!r}")
    sst = ds["sst"].values
    fits = [censored_normal_fit(yo, yc) for yo, yc in label_log10(ds)]
    return {"s_R": rrs_scale(ds, model_cfg),
            "sst_mean": float(np.mean(sst)), "sst_std": float(np.std(sst)),
            "y_mean": [f[0] for f in fits], "y_std": [f[1] for f in fits]}


def save_standardisation(standardisation, run_dir):
    """Write run_dir/standardisation.json (A4.2).
    Inputs: standardisation dict; run_dir. Outputs: path written."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "standardisation.json")
    with open(path, "w") as fh:
        json.dump(standardisation, fh, indent=1)
    return path


def load_standardisation(run_dir):
    """Inputs: run_dir. Outputs: the standardisation dict saved there."""
    with open(os.path.join(run_dir, "standardisation.json")) as fh:
        return json.load(fh)


# --- Folds (S3.2) and the early-stopping inner split (S3.3) --------------------------

SCHEMES = ("loso", "lat")


def station_table(ds):
    """One row per station, in north-to-south order (the AMT24 transect order).
    Inputs: ds (A4.1). Outputs: (stations (s,) str array, latitude (s,) mean
    latitude of each station's samples, degN)."""
    st, lat = ds["station"].values.astype(str), ds["lat"].values
    names = np.unique(st)
    mean_lat = np.array([lat[st == n].mean() for n in names])
    order = np.argsort(-mean_lat, kind="stable")
    return names[order], mean_lat[order]


def loso_folds(ds):
    """Leave one station out. Inputs: ds. Outputs: list of held-out station
    lists, one per fold, north to south."""
    return [[n] for n in station_table(ds)[0]]


def latitude_folds(ds, n_blocks):
    """Contiguous latitude blocks of near-equal station count (S3.2).
    Inputs: ds; n_blocks. Outputs: list of held-out station lists, north to
    south."""
    names, lat = station_table(ds)
    if not np.all(np.isfinite(lat)):
        raise ValueError("latitude folds need a finite latitude for every station")
    if n_blocks > names.size:
        raise ValueError(f"{n_blocks} blocks for {names.size} stations")
    return [b.tolist() for b in np.array_split(names, n_blocks)]


def make_folds(ds, cfg=DEFAULT_TRAIN):
    """All fold schemes (A4.2 folds.json content).
    Inputs: ds; cfg. Outputs: dict scheme -> {fold key '0', '1', ... ->
    list of held-out stations}."""
    blocks = {"loso": loso_folds(ds), "lat": latitude_folds(ds, cfg["n_lat_blocks"])}
    return {sch: {str(k): b for k, b in enumerate(blocks[sch])} for sch in SCHEMES}


def fold_indices(ds, held_out):
    """Inputs: ds; held_out (list of station ids). Outputs: (train_idx,
    held_idx) sample index arrays; every sample of a held-out station is
    held out, so no station is on both sides."""
    held = np.isin(ds["station"].values.astype(str), list(held_out))
    return np.flatnonzero(~held), np.flatnonzero(held)


def _split_seed(seed, scheme, fold):
    """Deterministic integer seed for one fold's inner split (independent of
    Python's hash randomisation)."""
    digest = hashlib.sha256(f"{seed}/{scheme}/{fold}".encode()).hexdigest()
    return int(digest[:12], 16)


def inner_split(stations, frac, seed):
    """Early-stopping split of a training fold by station (S3.3): a random
    fraction of its stations, at least one, at most all but one.
    Inputs: stations (list); frac; seed (int). Outputs: (fit_stations,
    val_stations), both sorted lists."""
    stations = sorted(stations)
    n_val = int(np.clip(round(frac * len(stations)), 1, len(stations) - 1))
    perm = np.random.default_rng(seed).permutation(len(stations))
    val = sorted(stations[i] for i in perm[:n_val])
    return [s for s in stations if s not in val], val


def _loses_censored(ds, train_st, val_st):
    """True if the inner fit (train_st minus val_st) has no censored label of
    a taxon that is censored somewhere in train_st."""
    st = ds["station"].values.astype(str)
    cen = ds["censored"].values
    in_train = np.isin(st, list(train_st))
    in_fit = in_train & ~np.isin(st, list(val_st))
    return bool(np.any(cen[in_train].any(axis=0) & ~cen[in_fit].any(axis=0)))


def _draw_inner(ds, train_st, cfg, scheme, fold):
    """S3.3 inner split for one fold, redrawn while it loses every censored
    label of a taxon (when cfg['inner_keep_censored']). Outputs: val stations."""
    for attempt in range(100):
        key = fold if attempt == 0 else f"{fold}#{attempt}"
        val = inner_split(train_st, cfg["inner_val_frac"], _split_seed(cfg["seed"], scheme, key))[1]
        if not cfg.get("inner_keep_censored") or not _loses_censored(ds, train_st, val):
            return val
    raise RuntimeError(f"no inner split keeps the censored labels for {scheme}/{fold}")


def make_inner_splits(ds, folds, cfg=DEFAULT_TRAIN):
    """Inner validation stations for every fold and for final/ (all samples).
    Inputs: ds; folds (make_folds output); cfg (inner_val_frac, seed,
    inner_keep_censored). Outputs: dict scheme -> fold -> list of
    inner-validation stations, plus 'final' -> list."""
    all_st = station_table(ds)[0].tolist()
    out = {}
    for sch, fd in folds.items():
        out[sch] = {}
        for k, held in fd.items():
            out[sch][k] = _draw_inner(ds, [s for s in all_st if s not in held], cfg, sch, k)
    out["final"] = _draw_inner(ds, all_st, cfg, "final", "-")
    return out


def save_folds(folds, inner, run_dir):
    """Write folds.json (A4.2: scheme -> fold -> held-out stations) and
    inner_splits.json (scheme -> fold -> inner-validation stations; 'final').
    Inputs: folds; inner; run_dir. Outputs: (folds path, inner path)."""
    os.makedirs(run_dir, exist_ok=True)
    paths = (os.path.join(run_dir, "folds.json"), os.path.join(run_dir, "inner_splits.json"))
    for obj, path in zip((folds, inner), paths):
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=1)
    return paths


def load_folds(run_dir):
    """Inputs: run_dir. Outputs: (folds, inner) dicts as saved by save_folds."""
    with open(os.path.join(run_dir, "folds.json")) as fh:
        folds = json.load(fh)
    with open(os.path.join(run_dir, "inner_splits.json")) as fh:
        return folds, json.load(fh)


# --- Augmentation (S3.4) ----------------------------------------------------------------

def member_spectrum(ds, i, rng):
    """Replicate sampling: one valid member 1-min spectrum of sample i, drawn
    uniformly, with sigma from S1.3's formula (pipeline.sigma_rrs) using the
    member's Rrs and the bin's sigma_bin and glint term.
    Inputs: ds (A4.1 with member_rrs, member_valid, sigma_bin,
    glint_ambiguity); i; rng. Outputs: (rrs, sigma) (w,) arrays, sr-1."""
    for v in ("member_rrs", "member_valid", "sigma_bin", "glint_ambiguity"):
        if v not in ds:
            raise ValueError(f"replicate sampling needs '{v}' in the dataset")
    valid = np.flatnonzero(ds["member_valid"].values[i])
    m = ds["member_rrs"].values[i, rng.choice(valid)]
    sig, _ = sigma_rrs(m, ds["sigma_bin"].values[i], ds["glint_ambiguity"].values[i],
                       DEFAULT_PIPELINE)
    return m, sig


def add_noise(rrs, sigma, rng):
    """Inputs: rrs, sigma (w,); rng. Outputs: rrs + eps * sigma, eps ~ N(0, 1)."""
    return rrs + rng.standard_normal(rrs.shape) * sigma


def response_weights(wl_src, centres, fwhm, lo, hi, edge="truncate"):
    """Gaussian spectral response of each output band, as weights on the
    source bands (each row sums to 1). Source bands are weighted by their
    local spacing, so any source grid is integrated correctly.
    edge 'truncate': only source bands inside [lo, hi] (the model range;
    outside it Rrs is least reliable, S2.2), renormalised; 'extend': all.
    Inputs: wl_src (w,) nm; centres (c,) nm; fwhm nm; lo, hi nm; edge.
    Outputs: (c, w) weight matrix."""
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    width = np.gradient(wl_src) if wl_src.size > 1 else np.ones(1)
    w = np.exp(-0.5 * ((wl_src[None, :] - centres[:, None]) / s) ** 2) * width[None, :]
    if edge == "truncate":
        w = w * ((wl_src >= lo) & (wl_src <= hi))[None, :]
    elif edge != "extend":
        raise ValueError(f"unknown edge rule {edge!r}")
    return w / w.sum(axis=1, keepdims=True)


def regular_grid(spacing, offset, lo, hi):
    """Inputs: spacing, offset (0 <= offset < spacing), lo, hi, nm.
    Outputs: centres lo + offset + k * spacing <= hi."""
    return np.arange(lo + offset, hi + 1e-9, spacing)


def degrade(wl, rrs, sigma, fwhm, centres, lo, hi, edge="truncate", floor=True):
    """Convolve with a Gaussian response of the given FWHM and sample at the
    new band centres (S3.4). sigma is propagated as (sum_j w_j^2 sigma_j^2)^1/2
    (independent band errors); with floor, it is then raised to the S1.3
    floor of the new Rrs, because independence is optimistic.
    Inputs: wl, rrs, sigma (w,) finite; fwhm nm; centres (c,) nm; lo, hi;
    edge; floor. Outputs: (centres, rrs_new, sigma_new)."""
    W = response_weights(wl, centres, fwhm, lo, hi, edge)
    r_new, s_new = W @ rrs, np.sqrt((W ** 2) @ sigma ** 2)
    if floor:
        s_new, _ = sigma_rrs(r_new, s_new, np.zeros_like(r_new), DEFAULT_PIPELINE)
    return centres, r_new, s_new


def band_dropout(n, keep_frac, rng):
    """Keep round(keep_frac * n) bands (at least one), chosen at random.
    Inputs: n bands; keep_frac; rng. Outputs: (n,) bool keep mask."""
    keep = np.zeros(n, bool)
    keep[rng.choice(n, max(1, int(round(keep_frac * n))), replace=False)] = True
    return keep


def augment_spectrum(wl, rrs, sigma, rng, aug, model_cfg=DEFAULT_MODEL, replicate=False):
    """Noise, then degradation, then band dropout, per the aug flags.
    Replicate sampling happens before (it picks rrs, sigma); noise is not
    added to a replicate draw (step-3 choice ii).
    Inputs: wl, rrs, sigma (w,); rng; aug (DEFAULT_TRAIN['augment']);
    model_cfg; replicate (True if rrs is a member draw). Outputs: (wl, rrs,
    sigma), restricted to finite bands in the model range, possibly on a
    new grid."""
    lo, hi = model_cfg["wl_range_nm"]
    ok = np.isfinite(rrs) & np.isfinite(sigma)
    if aug["edge"] == "truncate":
        ok &= (wl >= lo) & (wl <= hi)
    wl, rrs, sigma = wl[ok], rrs[ok], sigma[ok]
    if aug["noise"] and not replicate:
        rrs = add_noise(rrs, sigma, rng)
    if aug["spectral_degradation"]:
        if rng.random() < aug["convolve_prob"]:
            sp = rng.uniform(*aug["spacing_nm"])
            centres = regular_grid(sp, rng.uniform(0, sp), lo, hi)
            wl, rrs, sigma = degrade(wl, rrs, sigma, rng.uniform(*aug["fwhm_nm"]), centres,
                                     lo, hi, aug["edge"], aug["sigma_floor_after"])
        sel = (wl >= lo) & (wl <= hi)
        wl, rrs, sigma = wl[sel], rrs[sel], sigma[sel]
        if rng.random() < aug["dropout_prob"]:
            keep = band_dropout(wl.size, rng.uniform(*aug["keep_frac"]), rng)
            wl, rrs, sigma = wl[keep], rrs[keep], sigma[keep]
    return wl, rrs, sigma


def augmented_spectra(ds, rng, aug, model_cfg=DEFAULT_MODEL):
    """One augmented spectrum per sample (one epoch's draw).
    Inputs: ds (A4.1); rng; aug; model_cfg. Outputs: list of (wl, rrs,
    sigma) tuples, one per sample."""
    wl = ds["wavelength"].values
    out = []
    for i in range(ds.sizes["sample"]):
        if aug["replicate"]:
            r, s = member_spectrum(ds, i, rng)
        else:
            r, s = ds["rrs"].values[i], ds["sigma_rrs"].values[i]
        out.append(augment_spectrum(wl, r, s, rng, aug, model_cfg, replicate=aug["replicate"]))
    return out


def augmented_inputs(ds, standardisation, rng, aug, model_cfg=DEFAULT_MODEL, pad_to=None):
    """Model inputs from one epoch's augmented spectra, in the same layout as
    algorithm.prepare_inputs (tokens via Stage 2's spectrum_tokens and
    pad_tokens; SST z-scored with the fold statistics).
    Inputs: ds; standardisation; rng; aug; model_cfg; pad_to.
    Outputs: dict tokens, mask, wavelength, sst."""
    pairs = [spectrum_tokens(w, r, s, standardisation["s_R"], model_cfg)
             for w, r, s in augmented_spectra(ds, rng, aug, model_cfg)]
    tokens, mask, wavelength = pad_tokens([f for f, _ in pairs], [w for _, w in pairs], pad_to)
    sst = (ds["sst"].values - standardisation["sst_mean"]) / standardisation["sst_std"]
    return {"tokens": tokens, "mask": mask, "wavelength": wavelength,
            "sst": sst.astype(np.float32)[:, None]}


def no_augmentation(aug):
    """Inputs: aug dict. Outputs: copy with every augmentation off (evaluation)."""
    return dict(aug, replicate=False, noise=False, spectral_degradation=False)


SST_OFF_STD = 1e300     # z-scored SST underflows to exactly 0 (float32)


# --- Trainer (S3.3) ---------------------------------------------------------------

def cosine_lr(epoch, cfg=DEFAULT_TRAIN):
    """Learning rate for a 0-based epoch: cosine decay from learning_rate to
    0 over max_epochs (S3.3). Inputs: epoch; cfg. Outputs: float."""
    return float(cfg["learning_rate"] * 0.5 * (1 + np.cos(np.pi * epoch / cfg["max_epochs"])))


def label_arrays(ds, standardisation, model_cfg):
    """Inputs: ds; standardisation; model_cfg. Outputs: dict of the numpy
    label arrays prepare_labels returns (counts dropped)."""
    lab = prepare_labels(ds, standardisation, model_cfg)
    return {k: v for k, v in lab.items() if isinstance(v, np.ndarray)}


def eval_inputs(ds, standardisation, model_cfg, cfg=DEFAULT_TRAIN):
    """Unaugmented model inputs (evaluation), padded like the training batches.
    Inputs: ds; standardisation; model_cfg; cfg. Outputs: model_inputs dict."""
    return model_inputs(prepare_inputs(ds, standardisation, model_cfg, pad_to=cfg["pad_tokens"]))


def make_train_step(model, optimizer, n_labels):
    """Compiled step: one weight draw (local reparameterisation), dropout on,
    Adam update of the negative ELBO with N = n_labels (S2.4).
    Inputs: model; optimizer; n_labels. Outputs: step(x, lab, beta) -> loss parts."""
    @tf.function(reduce_retracing=True)
    def step(x, lab, beta):
        with tf.GradientTape() as tape:
            parts = elbo_loss(model(x, training=True), lab, model_kl(model), n_labels, beta)
        grads = tape.gradient(parts["loss"], model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return parts
    return step


def mean_nll(model, x, lab):
    """Mean NLL of the valid samples at the posterior-mean weights, dropout
    off (inner early-stopping criterion). Inputs: model; x; lab. Outputs: float."""
    set_weight_sampling(model, False)
    nll = np.asarray(gaussian_nll(model(x, training=False), lab))
    set_weight_sampling(model, True)
    return float((nll * lab["valid"]).sum() / max(lab["valid"].sum(), 1.0))


def epoch_inputs(ds, standardisation, rng, aug, model_cfg, cfg):
    """One epoch's (augmented) model inputs. Outputs: model_inputs dict."""
    x = augmented_inputs(ds, standardisation, rng, aug, model_cfg, pad_to=cfg["pad_tokens"])
    return model_inputs(x)


def run_epoch(step, x, lab, rng, batch_size, beta):
    """One pass over all labels in shuffled batches (last may be smaller).
    Outputs: dict of label-weighted mean loss, nll, kl_term."""
    n = len(x["sst"])
    perm, sums = rng.permutation(n), {"loss": 0.0, "nll": 0.0, "kl_term": 0.0}
    for a in range(0, n, batch_size):
        idx = perm[a:a + batch_size]
        parts = step({k: tf.constant(v[idx]) for k, v in x.items()},
                     {k: tf.constant(v[idx]) for k, v in lab.items()}, tf.constant(beta))
        for k in sums:
            sums[k] += float(parts[k]) * idx.size / n
    return sums


def fit(ds_fit, standardisation, n_epochs, cfg=DEFAULT_TRAIN, model_cfg=DEFAULT_MODEL,
        seed=0, ds_val=None):
    """Train a fresh model on ds_fit for up to n_epochs. With ds_val: early
    stopping on its NLL (patience), best epoch reported; weights are the
    last epoch's either way (the inner model is discarded after choosing
    the epoch count).
    Inputs: ds_fit (A4.1); standardisation; n_epochs; cfg; model_cfg; seed
    (augmentation, shuffling); ds_val (A4.1 or None).
    Outputs: (model, history DataFrame with epoch, lr, beta, loss, nll, kl,
    kl_term [, val_nll]; best_epoch_count or None)."""
    model = build_model(model_cfg)
    set_weight_sampling(model, True)
    lab = label_arrays(ds_fit, standardisation, model_cfg)
    n_labels = int(lab["valid"].sum())
    opt = keras.optimizers.Adam(cfg["learning_rate"])
    step = make_train_step(model, opt, n_labels)
    val = None if ds_val is None else (eval_inputs(ds_val, standardisation, model_cfg, cfg),
                                       label_arrays(ds_val, standardisation, model_cfg))
    rng, rows, best, since = np.random.default_rng(seed), [], (np.inf, None), 0
    for epoch in range(n_epochs):
        lr, beta = cosine_lr(epoch, cfg), kl_weight(epoch, cfg["max_epochs"], model_cfg)
        opt.learning_rate.assign(lr)
        x = epoch_inputs(ds_fit, standardisation, rng, cfg["augment"], model_cfg, cfg)
        rec = dict(epoch=epoch, lr=lr, beta=beta, n_labels=n_labels,
                   **run_epoch(step, x, lab, rng, cfg["batch_size"], beta))
        rec["kl"] = float(model_kl(model))                 # nats, end of epoch
        if val is not None:
            rec["val_nll"] = mean_nll(model, *val)
            best, since = ((rec["val_nll"], epoch + 1), 0) if rec["val_nll"] < best[0] \
                else (best, since + 1)
        rows.append(rec)
        if val is not None and since >= cfg["patience"]:
            break
    return model, pd.DataFrame(rows), best[1]


def fold_seed(cfg, name):
    """Inputs: cfg (seed); name (e.g. 'loso/3', 'final'). Outputs: int seed."""
    return _split_seed(cfg["seed"], "train", name)


def train_fold(ds, train_idx, inner_val_stations, cfg=DEFAULT_TRAIN, model_cfg=DEFAULT_MODEL,
               name="fold"):
    """S3.3 for one fold: standardise on the fold's training samples; inner
    run with early stopping on the inner-validation stations; refit a fresh
    model on all training samples for the chosen number of epochs.
    Inputs: ds; train_idx (sample indices); inner_val_stations; cfg;
    model_cfg; name (seeds). Outputs: dict model, standardisation,
    history (refit), inner_history, n_epochs."""
    tr = ds.isel(sample=train_idx)
    st = fit_standardisation(tr, model_cfg, cfg)
    if cfg.get("sst_off"):
        st = dict(st, sst_mean=0.0, sst_std=SST_OFF_STD)
    fit_idx, val_idx = fold_indices(tr, inner_val_stations)
    seed = fold_seed(cfg, name)
    _, inner_hist, n_ep = fit(tr.isel(sample=fit_idx), st, cfg["max_epochs"], cfg, model_cfg,
                              seed, ds_val=tr.isel(sample=val_idx))
    model, hist, _ = fit(tr, st, n_ep, cfg, model_cfg, seed + 1)
    return {"model": model, "standardisation": st, "history": hist,
            "inner_history": inner_hist, "n_epochs": int(n_ep)}


def save_fold(result, fold_dir):
    """Write one fold in the A4.2 layout: model.weights.h5 (+ model_config.json),
    standardisation.json, history.csv, plus inner_history.csv.
    Inputs: train_fold result; fold_dir. Outputs: None."""
    save_model(result["model"], fold_dir)
    save_standardisation(result["standardisation"], fold_dir)
    result["history"].to_csv(os.path.join(fold_dir, "history.csv"), index=False)
    result["inner_history"].to_csv(os.path.join(fold_dir, "inner_history.csv"), index=False)


def run_config(cfg, model_cfg, data_hashes):
    """config.json content (A4.2): DEFAULT_MODEL, DEFAULT_TRAIN, data hashes, seeds."""
    return {"model": model_cfg, "train": cfg, "data_hashes": data_hashes,
            "seeds": {"model": model_cfg["seed"], "train": cfg["seed"]}}


def train_run(ds, run_dir, cfg=DEFAULT_TRAIN, model_cfg=DEFAULT_MODEL, data_hashes=None,
              schemes=SCHEMES, final=True, only=None, verbose=True):
    """Train and save a whole run (A4.2). Folds already saved (model weights
    present) are skipped, so an interrupted run resumes.
    Inputs: ds (training set); run_dir; cfg; model_cfg; data_hashes;
    schemes; final (also train final/ on all samples); only (list of fold
    directory names to restrict to, or None); verbose.
    Outputs: dict fold directory name -> chosen epoch count."""
    os.makedirs(run_dir, exist_ok=True)
    folds = make_folds(ds, cfg)
    inner = make_inner_splits(ds, folds, cfg)
    save_folds(folds, inner, run_dir)
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(run_config(cfg, model_cfg, data_hashes or {}), fh, indent=1, default=list)
    jobs = [(f"fold_{sch}_{k}", f"{sch}/{k}", held, inner[sch][k])
            for sch in schemes for k, held in folds[sch].items()]
    if final:
        jobs.append(("final", "final", [], inner["final"]))
    done = {}
    for dirname, name, held, val in jobs:
        fold_dir = os.path.join(run_dir, dirname)
        if (only is not None and dirname not in only) or \
                os.path.exists(os.path.join(fold_dir, "model.weights.h5")):
            continue
        res = train_fold(ds, fold_indices(ds, held)[0], val, cfg, model_cfg, name)
        save_fold(res, fold_dir)
        done[dirname] = res["n_epochs"]
        if verbose:
            print(f"{dirname}: {res['n_epochs']} epochs", flush=True)
    return done


# --- Runs (S3.5) -------------------------------------------------------------------------

def _no_degradation():
    return dict(DEFAULT_TRAIN["augment"], spectral_degradation=False)


# run_id -> (DEFAULT_MODEL overrides, DEFAULT_TRAIN overrides, schemes, final/).
# Main: both fold schemes plus final/; ablations: LOSO only (S3.5). The
# counter-binning ablation (S2.8) waits for Stage 2 to build that model.
RUNS = {
    "main": ({}, {}, ("loso", "lat"), True),
    "abl_corr_diag": ({"corr_mode": "diag"}, {}, ("loso",), False),
    "abl_corr_input": ({"corr_mode": "input"}, {}, ("loso",), False),
    # Deterministic head (step-5 PROPOSED): no KL (beta 0) and posterior std
    # fixed at 1e-6 (no KL gradient moves it), so every weight draw equals
    # the means and Stage 2's predict works unchanged (epistemic ~ 0).
    "abl_det_head": ({"beta": 0.0, "posterior_init_std": 1e-6}, {}, ("loso",), False),
    "abl_no_degradation": ({}, {"augment": _no_degradation()}, ("loso",), False),
    "abl_sst_off": ({}, {"sst_off": True}, ("loso",), False),
    "abl_414_660": ({"wl_range_nm": (414.0, 660.0)}, {}, ("loso",), False),
}


def run_settings(run_id):
    """Inputs: run_id (key of RUNS). Outputs: (cfg, model_cfg, schemes, final)."""
    m_over, t_over, schemes, final = RUNS[run_id]
    cfg = copy.deepcopy(dict(DEFAULT_TRAIN, **t_over))
    return cfg, dict(DEFAULT_MODEL, **m_over), schemes, final


def runs_root(pipeline_cfg=DEFAULT_PIPELINE):
    """Outputs: <DERIVED_ROOT>/runs (A4.2)."""
    return os.path.join(derived_root(pipeline_cfg), "runs")


def train_named_run(run_id, only=None):
    """Train (or resume) one S3.5 run into <DERIVED_ROOT>/runs/<run_id>/.
    Inputs: run_id; only (fold directory names, or None for all).
    Outputs: dict fold directory -> chosen epoch count (folds trained now)."""
    cfg, model_cfg, schemes, final = run_settings(run_id)
    data, hashes = load_data(cfg)
    return train_run(data["train"], os.path.join(runs_root(), run_id), cfg, model_cfg,
                     hashes, schemes, final, only)


def main():
    """CLI: python -m epft_up.claude_fun.train --run main [--only fold_loso_0 ...]."""
    import argparse
    ap = argparse.ArgumentParser(description="Train S3.5 runs (resumable).")
    ap.add_argument("--run", required=True, choices=list(RUNS) + ["all"])
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    for run_id in (RUNS if args.run == "all" else [args.run]):
        print(f"=== {run_id}", flush=True)
        train_named_run(run_id, args.only)


if __name__ == "__main__":
    main()
