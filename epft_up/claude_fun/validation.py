"""Claude Fun validation (cf_design.md, Stage 4, S4.1-S4.7). Owned by Stage 4.

Step 1: loading Stage 3 runs, held-out and transfer predictions (cached as
netCDF), and the S4.3 metric functions. Later steps add baselines (S4.4),
resolution robustness (S4.5), transfer (S4.6) and attribution (S4.7).

Conventions used throughout (deviations approved before step 1, option A):
- runs are CTD-only (S1.10 was never run); Stage 3's `loso` scheme is the
  design's LOGO, since every AMT24 station falls on its own solar day;
- predictions are log10(cells mL-1) marginals and joint moments from Stage
  2's `predict` (A4.2); metrics never touch the model directly.

Label conventions for scoring (approved at step 1, see DEFAULT_VALID):
- observed labels: abundance finite and not censored, as log10;
- censored labels: scored only by their own censored NLL and P(y < DL);
- missing labels: skipped for that taxon (one transfer Pro value).
"""
import json
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy import special, stats

from epft_up.claude_fun.algorithm import TAXA, load_model, predict
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, derived_root
from epft_up.claude_fun.pipeline import sigma_rrs
from epft_up.claude_fun.train import (degrade, fold_indices, load_folds, load_standardisation,
                                      regular_grid, runs_root)
from epft_up.claude_fun import attribution as A
from epft_up.claude_fun.algorithm import build_model, prepare_inputs, variational_layers
from epft_up.moana.algorithm import _coef_matrix, run_moana, standardize
from epft_up.moana.io import load_luts
from epft_up.moana.pipeline import resample_to_moana
from epft_up.moana.train import train_moana
from epft_up.moana.validation import _predict_from_trained, seegers_metrics

DEFAULT_VALID = {
    # S2.5 default number of posterior weight draws per prediction.
    "T": 200,
    # Seed of the energy-score Monte Carlo draws (approved, step 1).
    # Prediction draws need no seed: each variational layer has its own SeedGenerator seeded from the
    # saved model_config (Stage 2), so a freshly loaded fold model always
    # gives the same T draws.
    "es_seed": 0,
    # S4.3 central intervals for coverage.
    "levels": (0.68, 0.95),
    # Nominal levels for the reliability plot (S4.3), 5 % steps.
    "reliability_levels": tuple(np.round(np.arange(0.05, 0.96, 0.05), 2)),
    # PIT histogram bins (S4.3).
    "pit_bins": 10,
    # Monte Carlo draws for the energy score (no closed form in 3-D; approved, step 1).
    "es_draws": 2000,
    # Add the Poisson counting variance (log10 e)^2 / n_events to the predicted
    # variance when scoring observed labels: the model was trained against
    # labels carrying this noise (S2.4) but predict() leaves it out (S2.5).
    # <= 0.025 dex on AMT24 and the transfer set (min 306 events) (approved, step 1).
    "counting_noise": True,
    # Point prediction for bias/MAE/R2/RMSE: the predictive median 10^mu
    # (log-space mean), consistent with log-space bias and MAE (approved, step 1).
    "point": "median",
    # Lange Table 1 caption: R2 on untransformed Pro, log10 for Syn and Peuk;
    # same scale choice as the MOANA reproduction (moana.validation).
    "r2_scale": {"pro": "linear", "syn": "log10", "peuk": "log10"},
    # Predictions cache: <DERIVED_ROOT>/validation/<run_id>/<name>.nc.
    "out_subdir": "validation",
    # MOANA retraining (S4.4 item 2) with epft_up.moana.train.train_moana:
    # its defaults, i.e. no PCA centring (moana_design 4.4), Lange's 0.1 %
    # PC cut, SST for Pro only (Lange Table 1 hyperspectral chosen models and
    # the operational LUT). Censored Pro enters as 0 cells mL-1, as stored in
    # A4.1 and as Lange's linear Pro regression would see it (approved, step 2).
    # MOANA is scored on point metrics only: it has no predictive
    # distribution (approved, step 2).
    "moana": {"center": False, "sd_frac": 1e-3,
              "use_sst": {"pro": True, "syn": False, "peuk": False}},
    # SST permutation importance (S4.3): permutations of SST across the
    # held-out samples, seed of the permutations (approved, step 3).
    "n_perm": 20,
    "perm_seed": 0,
    # PIT bins for the AMT24 CV (n = 22-26 per taxon: 5 bins, about 5 per
    # bin; approved, step 3). pit_bins (10) is kept for the transfer set (n = 60).
    "pit_bins_cv": 5,
    # S4.5 degraded grids. moana: Stage 1's shared linear resampler onto the
    # LUT grid; oci: Gaussian 5 nm FWHM sampled every 2.5 nm from 400 nm,
    # through Stage 3's degrade (kernel truncated to 400-700 nm); multi: the
    # six band centres, linearly interpolated (no band response).
    # Sigma is propagated as (sum w^2 sigma^2)^1/2 and floored to S1.3's floor
    # of the new Rrs, as in Stage 3 augmentation.
    "grids": {"moana": {"kind": "linear", "centres": "moana_lut"},
              "oci": {"kind": "gaussian", "fwhm_nm": 5.0, "spacing_nm": 2.5, "start_nm": 400.0},
              "multi": {"kind": "linear", "centres": [412.0, 443.0, 490.0, 510.0, 555.0, 670.0]}},
    # S4.5 pass criterion: median |dmu| / sigma_total < 0.25 for (a), (b);
    # grids, sigma propagation + floor, native sigma_total as denominator and
    # scoring every LOSO run approved by proceeding (step 4).
    "robust_threshold": 0.25,
    "robust_grids_tested": ("moana", "oci"),
}

# Lange et al. 2020 tables (S4.4 item 4), transcribed by Stage 4.
LANGE_CSV = os.path.join(os.path.dirname(__file__), "reference", "lange2020_tables.csv")

LOG10_E = 1.0 / np.log(10.0)


# --- Runs and predictions (A4.2) ------------------------------------------------------

def run_path(run_id, pipeline_cfg=DEFAULT_PIPELINE):
    """Inputs: run_id; pipeline_cfg. Outputs: <DERIVED_ROOT>/runs/<run_id>."""
    return os.path.join(runs_root(pipeline_cfg), run_id)


def fold_list(run_dir, scheme):
    """Folds of one scheme as saved by Stage 3 (folds.json).
    Inputs: run_dir; scheme ('loso' or 'lat'). Outputs: list of
    (fold directory name, held-out station list), in folds.json order."""
    folds, _ = load_folds(run_dir)
    return [(f"fold_{scheme}_{k}", st) for k, st in folds[scheme].items()]


def predict_dir(model_dir, ds, T, repeats=1):
    """Predict ds with the model and standardisation saved in model_dir.
    The model is freshly loaded, so its weight draws are reproducible; with
    repeats > 1 predict runs again on the same model, whose noise
    generators have advanced, giving independent draws (used to measure
    the Monte Carlo noise of T draws).
    Inputs: model_dir (a fold_* or final/ directory); ds (A4.1); T; repeats.
    Outputs: Stage 2 prediction Dataset (A4.2) of the last repeat."""
    model, st = load_model(model_dir), load_standardisation(model_dir)
    for _ in range(repeats):
        out = predict(model, ds, st, T=T)
    return out


def cv_predictions(run_dir, ds, scheme, cfg=DEFAULT_VALID):
    """Held-out predictions of every fold of a scheme, one row per sample.
    Each sample is predicted by the one fold that held it out, with that
    fold's own standardisation (Stage 3 note 5).
    Inputs: run_dir; ds (the training set the run used); scheme; cfg.
    Outputs: Dataset in ds sample order, with A4.2 variables plus `fold`."""
    return by_fold(run_dir, ds, scheme, lambda name, tr, idx: predict_dir(
        os.path.join(run_dir, name), ds.isel(sample=idx), cfg["T"], cfg.get("repeats", 1)))


def final_predictions(run_dir, ds, cfg=DEFAULT_VALID):
    """Predictions of the run's final/ model (all AMT24 samples) on ds,
    e.g. the transfer set (S4.6). Inputs: run_dir; ds; cfg. Outputs: Dataset."""
    return predict_dir(os.path.join(run_dir, "final"), ds, cfg["T"], cfg.get("repeats", 1))


def cache_path(run_id, name, cfg=DEFAULT_VALID, pipeline_cfg=DEFAULT_PIPELINE):
    """Inputs: run_id; name (e.g. 'cv_loso'); cfg; pipeline_cfg.
    Outputs: <DERIVED_ROOT>/validation/<run_id>/<name>.nc."""
    return os.path.join(derived_root(pipeline_cfg), cfg["out_subdir"], run_id, f"{name}.nc")


def cached(path, compute, cfg=DEFAULT_VALID, key=""):
    """Load predictions from path if written with the same T and key (a
    string describing any other input, e.g. a degraded grid's spec),
    otherwise compute() and write them. Inputs: path; compute (no-argument
    function returning a Dataset); cfg. Outputs: Dataset."""
    if os.path.exists(path):
        with xr.open_dataset(path) as old:
            if old.attrs.get("T") == cfg["T"] and old.attrs.get("key", "") == key:
                return old.load()
    out = compute().assign_attrs(T=cfg["T"], key=key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_netcdf(path)
    return out


def run_predictions(run_id, data, cfg=DEFAULT_VALID):
    """All cached predictions of one run: each CV scheme saved in its
    folds.json, plus the final/ model on the transfer set when present.
    Inputs: run_id; data ({'train', 'transfer'} from train.load_data); cfg.
    Outputs: dict name -> Dataset ('cv_loso', 'cv_lat', 'transfer')."""
    rd = run_path(run_id)
    folds, _ = load_folds(rd)
    out = {f"cv_{s}": cached(cache_path(run_id, f"cv_{s}", cfg),
                             lambda s=s: cv_predictions(rd, data["train"], s, cfg), cfg)
           for s in folds}
    if os.path.isdir(os.path.join(rd, "final")):
        out["transfer"] = cached(cache_path(run_id, "transfer", cfg),
                                 lambda: final_predictions(rd, data["transfer"], cfg), cfg)
    return out


# --- Labels -----------------------------------------------------------------------------

def observed_log10(ds):
    """Labels for scoring, in log10(cells mL-1).
    Inputs: ds (A4.1). Outputs: dict of (n, 3) arrays: y (NaN unless
    observed), obs, cen (bool), log_dl (NaN unless censored), count_var
    ((log10 e)^2 / n_events where observed and n_events > 0, else 0)."""
    ab, cen = ds["abundance"].values.astype(float), ds["censored"].values.astype(bool)
    obs = np.isfinite(ab) & ~cen & (ab > 0)
    y = np.where(obs, np.log10(np.where(obs, ab, 1.0)), np.nan)
    dl = ds["dl"].values.astype(float)
    log_dl = np.where(cen, np.log10(np.where(cen, dl, 1.0)), np.nan)
    n_ev = ds["n_events"].values.astype(float)
    has_n = obs & np.isfinite(n_ev) & (n_ev > 0)
    count_var = np.where(has_n, LOG10_E ** 2 / np.where(has_n, n_ev, 1.0), 0.0)
    return {"y": y, "obs": obs, "cen": cen, "log_dl": log_dl, "count_var": count_var}


def scoring_sigma(pred, labels, cfg=DEFAULT_VALID):
    """Per-taxon predictive sigma used for scoring: sqrt(total variance
    [+ counting variance]). Inputs: pred (A4.2); labels (observed_log10); cfg.
    Outputs: (n, 3) array."""
    var = np.square(pred["sigma"].values)
    if cfg["counting_noise"]:
        var = var + labels["count_var"]
    return np.sqrt(var)


# --- Point metrics (S4.3, Lange Table 1) -------------------------------------------------

def point_metrics(pred, y_log10, scale):
    """Bias, MAE and R2 exactly as the MOANA reproduction computes them
    (moana.validation.seegers_metrics), plus RMSE in log10. Non-positive
    predictions (possible for MOANA's linear Pro) are left out of the
    scores and counted, as in the reproduction.
    Inputs: pred (n,) point prediction in cells mL-1 (10^mu for Claude
    Fun); y_log10 (n,) observed log10, NaN = not scored; scale ('linear' or
    'log10', for R2). Outputs: dict n, n_nonpos, bias, mae, r2, rmse."""
    scored = np.isfinite(y_log10) & np.isfinite(pred)
    m = seegers_metrics(pred[scored], 10.0 ** y_log10[scored], scale)
    pos = scored & (pred > 0)
    d = np.log10(pred[pos]) - y_log10[pos]
    rmse = float(np.sqrt(np.mean(d ** 2))) if pos.sum() >= 3 else np.nan
    return {"n": m["n"], "n_nonpos": m["n_censored"], "bias": m["bias"], "mae": m["mae"],
            "r2": m["r2"], "rmse": rmse}


def point_prediction(pred):
    """Point prediction in cells mL-1: a baseline's stored `point`, else the
    predictive median 10^mean (DEFAULT_VALID['point']).
    Inputs: pred Dataset. Outputs: (n, 3) array."""
    return pred["point"].values if "point" in pred else 10.0 ** pred["mean"].values


# --- Univariate probabilistic metrics (S4.3) ---------------------------------------------

def gaussian_nll(y, mu, sigma):
    """-log N(y; mu, sigma^2), elementwise. Inputs: arrays. Outputs: array."""
    z = (y - mu) / sigma
    return 0.5 * z ** 2 + np.log(sigma) + 0.5 * np.log(2 * np.pi)


def censored_nll(log_dl, mu, sigma):
    """-log P(y < log_dl) under N(mu, sigma^2): the censored term of the
    training likelihood (S2.4, marginal form). Inputs: arrays. Outputs: array."""
    return -special.log_ndtr((log_dl - mu) / sigma)


def crps_gaussian(y, mu, sigma):
    """Closed-form CRPS of N(mu, sigma^2) at y (Gneiting & Raftery 2007):
    sigma [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]. Same units as y.
    Inputs: arrays. Outputs: array."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * special.ndtr(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def pit_values(y, mu, sigma):
    """Probability integral transform Phi((y - mu) / sigma): uniform on [0, 1]
    for a calibrated Gaussian. Inputs: arrays. Outputs: array."""
    return special.ndtr((y - mu) / sigma)


def interval_coverage(y, mu, sigma, level):
    """Fraction of y inside the central `level` interval of N(mu, sigma^2).
    Inputs: arrays; level in (0, 1). Outputs: float (NaN if no data)."""
    if np.size(y) == 0:
        return np.nan
    half = special.ndtri(0.5 + level / 2)
    return float(np.mean(np.abs(y - mu) <= half * sigma))


def reliability_curve(y, mu, sigma, levels):
    """Empirical coverage of central intervals at each nominal level
    (reliability diagram). Inputs: arrays; levels. Outputs: (len(levels),)."""
    return np.array([interval_coverage(y, mu, sigma, lv) for lv in levels])


def pit_histogram(pit, bins):
    """Counts of PIT values in `bins` equal bins on [0, 1].
    Inputs: pit array; bins int. Outputs: (bins,) int array."""
    return np.histogram(pit, bins=bins, range=(0.0, 1.0))[0]


def taxon_scores(pred, labels, k, cfg=DEFAULT_VALID):
    """All S4.3 per-taxon scores for taxon index k.
    Inputs: pred (A4.2); labels (observed_log10); k; cfg.
    Outputs: dict (point metrics on observed labels; NLL, CRPS, coverage on
    observed labels with the scoring sigma; censored NLL and P(y < DL) on
    censored labels; mean aleatoric / epistemic / total sigma)."""
    mu = pred["mean"].values[:, k]
    sig = scoring_sigma(pred, labels, cfg)[:, k]
    o, c = labels["obs"][:, k], labels["cen"][:, k]
    y = labels["y"][o, k]
    out = point_metrics(point_prediction(pred)[:, k], labels["y"][:, k], cfg["r2_scale"][TAXA[k]])
    out.update(n_cen=int(c.sum()),
               nll=float(np.mean(gaussian_nll(y, mu[o], sig[o]))) if o.any() else np.nan,
               crps=float(np.mean(crps_gaussian(y, mu[o], sig[o]))) if o.any() else np.nan)
    for lv in cfg["levels"]:
        out[f"cov{round(lv * 100)}"] = interval_coverage(y, mu[o], sig[o], lv)
    out["nll_cen"] = float(np.mean(censored_nll(labels["log_dl"][c, k], mu[c], sig[c]))) if c.any() else np.nan
    out["p_below_dl"] = float(np.mean(special.ndtr((labels["log_dl"][c, k] - mu[c]) / sig[c]))) if c.any() else np.nan
    out.update(sigma_parts(pred, k))
    return out


def sigma_parts(pred, k):
    """Mean aleatoric, epistemic and total sigma of taxon k over samples.
    Inputs: pred (A4.2); k. Outputs: dict sig_ale, sig_epi, sig_tot (dex)."""
    d = lambda v: np.sqrt(pred[v].values[:, k, k])  # noqa: E731
    return {"sig_ale": float(d("cov_aleatoric").mean()), "sig_epi": float(d("cov_epistemic").mean()),
            "sig_tot": float(d("cov_total").mean())}


# --- Joint metrics (S4.3) -----------------------------------------------------------------

def mahalanobis2(y, mean, cov):
    """Squared Mahalanobis distance per sample. Inputs: y, mean (n, d);
    cov (n, d, d). Outputs: (n,)."""
    L = np.linalg.cholesky(cov)
    u = np.linalg.solve(L, (y - mean)[..., None])[..., 0]
    return np.sum(u ** 2, axis=1)


def joint_nll(y, mean, cov):
    """-log N_d(y; mean, cov) per sample. Inputs: y, mean (n, d); cov
    (n, d, d). Outputs: (n,)."""
    d = y.shape[1]
    logdet = 2 * np.sum(np.log(np.diagonal(np.linalg.cholesky(cov), axis1=1, axis2=2)), axis=1)
    return 0.5 * (mahalanobis2(y, mean, cov) + logdet + d * np.log(2 * np.pi))


def ellipsoid_coverage(d2, level, dof):
    """Fraction of samples inside the `level` joint ellipsoid: d2 <=
    chi2_dof quantile. Inputs: d2 (n,); level; dof. Outputs: float."""
    return float(np.mean(d2 <= stats.chi2.ppf(level, dof))) if np.size(d2) else np.nan


def energy_score(y, mean, cov, n_draws, rng):
    """Monte Carlo energy score E||X - y|| - 0.5 E||X - X'|| with X, X'
    independent draws from N(mean, cov); reduces to the CRPS in 1-D.
    Inputs: y, mean (n, d); cov (n, d, d); n_draws; rng (numpy Generator).
    Outputs: (n,) array."""
    L = np.linalg.cholesky(cov)
    n, d = y.shape
    x1 = mean[:, None, :] + np.einsum("nij,nmj->nmi", L, rng.standard_normal((n, n_draws, d)))
    x2 = mean[:, None, :] + np.einsum("nij,nmj->nmi", L, rng.standard_normal((n, n_draws, d)))
    term1 = np.linalg.norm(x1 - y[:, None, :], axis=2).mean(axis=1)
    return term1 - 0.5 * np.linalg.norm(x1 - x2, axis=2).mean(axis=1)


def joint_scores(pred, labels, cfg=DEFAULT_VALID):
    """S4.3 joint scores on samples with all three taxa observed (censored
    or missing taxa have no point in 3-D; approved, step 1). Covariance = total
    [+ diagonal counting variance]. Inputs: pred; labels; cfg.
    Outputs: dict n, joint_nll, energy, cov68_joint, cov95_joint."""
    full = labels["obs"].all(axis=1)
    y, mean = labels["y"][full], pred["mean"].values[full]
    cov = pred["cov_total"].values[full].copy()
    if cfg["counting_noise"]:
        cov = cov + labels["count_var"][full][:, :, None] * np.eye(3)
    d2 = mahalanobis2(y, mean, cov)
    es = energy_score(y, mean, cov, cfg["es_draws"], np.random.default_rng(cfg["es_seed"]))
    out = {"n": int(full.sum()), "joint_nll": float(joint_nll(y, mean, cov).mean()),
           "energy": float(es.mean())}
    for lv in cfg["levels"]:
        out[f"cov{round(lv * 100)}_joint"] = ellipsoid_coverage(d2, lv, 3)
    return out


# --- Baselines (S4.4) ------------------------------------------------------------------------

def gaussian_prediction(ds, mean, cov):
    """Prediction Dataset in the A4.2 layout for a model without weight
    uncertainty (aleatoric = total, epistemic = 0).
    Inputs: ds (A4.1, the predicted samples); mean (n, 3); cov (n, 3, 3),
    log10(cells mL-1). Outputs: Dataset."""
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    stt = ("sample", "taxon", "taxon2")
    return xr.Dataset(
        {"mean": (("sample", "taxon"), mean), "sigma": (("sample", "taxon"), sd),
         "cov_aleatoric": (stt, cov), "cov_epistemic": (stt, np.zeros_like(cov)),
         "cov_total": (stt, cov), "corr": (stt, cov / (sd[:, :, None] * sd[:, None, :]))},
        coords={"taxon": list(TAXA), "taxon2": list(TAXA), "station": ("sample", ds["station"].values)})


def point_dataset(ds, point):
    """Point-only prediction Dataset (MOANA). Inputs: ds; point (n, 3) cells
    mL-1. Outputs: Dataset with `point` (sample, taxon)."""
    return xr.Dataset({"point": (("sample", "taxon"), point, {"units": "cells mL-1"})},
                      coords={"taxon": list(TAXA), "station": ("sample", ds["station"].values)})


def climatology(ds, standardisation):
    """Climatology null (S4.4 item 1): every sample gets the training-fold
    label mean and standard deviation (the fold's standardisation.json, so
    Pro uses Stage 3's censored-normal fit), independent taxa.
    Inputs: ds (samples to predict); standardisation dict. Outputs: Dataset."""
    n = ds.sizes["sample"]
    mean = np.tile(np.asarray(standardisation["y_mean"], float), (n, 1))
    cov = np.tile(np.diag(np.square(standardisation["y_std"])), (n, 1, 1))
    return gaussian_prediction(ds, mean, cov)


def by_fold(run_dir, ds, scheme, predict_fold):
    """Held-out predictions of any model on a run's folds (identical folds
    for every model, S4.2). Inputs: run_dir; ds; scheme; predict_fold(name,
    train_idx, held_idx) -> Dataset for the held-out samples.
    Outputs: Dataset in ds sample order with `fold`."""
    parts = []
    for name, held in fold_list(run_dir, scheme):
        tr, idx = fold_indices(ds, held)
        parts.append(predict_fold(name, tr, idx).assign(
            fold=("sample", np.full(idx.size, name)), sample_index=("sample", idx)))
    out = xr.concat(parts, dim="sample").sortby("sample_index")
    if not np.array_equal(out["sample_index"].values, np.arange(ds.sizes["sample"])):
        raise ValueError(f"scheme {scheme}: samples not held out exactly once")
    return out.drop_vars("sample_index")


def climatology_cv(run_dir, ds, scheme):
    """Climatology on each fold, from that fold's saved standardisation.
    Inputs: run_dir; ds; scheme. Outputs: Dataset (as cv_predictions)."""
    return by_fold(run_dir, ds, scheme, lambda name, tr, idx: climatology(
        ds.isel(sample=idx), load_standardisation(os.path.join(run_dir, name))))


def observed_statistics(ds):
    """Mean and population standard deviation of the observed log10 labels
    per taxon (censored and missing labels ignored). Inputs: ds.
    Outputs: dict y_mean, y_std (3-lists)."""
    y = observed_log10(ds)["y"]
    return {"y_mean": np.nanmean(y, axis=0).tolist(), "y_std": np.nanstd(y, axis=0).tolist()}


def climatology_observed_cv(run_dir, ds, scheme):
    """Observed-only climatology (approved, step 2): training-fold mean and
    std of the observed labels. It differs from climatology_cv only for Pro
    (the one censored taxon), where the Tobit statistics are a weak null
    against observed Pro. Inputs: run_dir; ds; scheme. Outputs: Dataset."""
    return by_fold(run_dir, ds, scheme, lambda name, tr, idx: climatology(
        ds.isel(sample=idx), observed_statistics(ds.isel(sample=tr))))


def moana_inputs(ds):
    """MOANA's inputs from an A4.1 dataset: Stage 1 Rrs linearly resampled
    onto the LUT grid (414-660 nm, 2 nm) with the shared resampler (Stage 1
    open question 1), over each spectrum's finite bands (all of them for
    AMT24 and the transfer set), abundances as stored (0 where censored,
    NaN where missing) and SST. Inputs: ds. Outputs: dict rrs (n, 124),
    counts {taxon: (n,)}, sst (n,)."""
    wl = ds["wavelength"].values
    rrs = np.vstack([resample_to_moana(r[np.isfinite(r)][None], wl[np.isfinite(r)])
                     for r in ds["rrs"].values])
    if not np.all(np.isfinite(rrs)):
        raise ValueError("non-finite Rrs on the MOANA grid")
    ab = ds["abundance"].values.astype(float)
    return {"rrs": rrs, "counts": {t: ab[:, k] for k, t in enumerate(TAXA)},
            "sst": ds["sst"].values.astype(float)}


def moana_fit(inp, idx, cfg=DEFAULT_VALID):
    """Retrain MOANA (Lange's PCA + stepwise regressions) on samples idx.
    Inputs: inp (moana_inputs); idx; cfg. Outputs: train_moana model dict."""
    m = cfg["moana"]
    return train_moana(inp["rrs"][idx], {t: c[idx] for t, c in inp["counts"].items()},
                       sst=inp["sst"][idx], center=m["center"], sd_frac=m["sd_frac"],
                       use_sst=m["use_sst"])


def moana_point(model, inp, idx):
    """Point predictions of a retrained MOANA (cells mL-1; Pro linear and
    possibly <= 0). Inputs: model; inp; idx. Outputs: (len(idx), 3)."""
    p = _predict_from_trained(model, inp["rrs"][idx], inp["sst"][idx])
    return np.column_stack([p[t] for t in TAXA])


def moana_cv(run_dir, ds, scheme, cfg=DEFAULT_VALID):
    """MOANA retrained on each fold's training samples (S4.4 item 2).
    Inputs: run_dir; ds; scheme; cfg. Outputs: point Dataset with `fold`."""
    inp = moana_inputs(ds)
    return by_fold(run_dir, ds, scheme, lambda name, tr, idx: point_dataset(
        ds.isel(sample=idx), moana_point(moana_fit(inp, tr, cfg), inp, idx)))


def moana_insample(ds, cfg=DEFAULT_VALID):
    """MOANA retrained on all samples and evaluated on them (Lange
    Arrangement 1). Inputs: ds; cfg. Outputs: (point Dataset, model)."""
    inp = moana_inputs(ds)
    idx = np.arange(ds.sizes["sample"])
    model = moana_fit(inp, idx, cfg)
    return point_dataset(ds, moana_point(model, inp, idx)), model


def moana_transfer(train_ds, target_ds, cfg=DEFAULT_VALID):
    """MOANA retrained on all of train_ds (AMT24), applied to target_ds
    (the transfer set, S4.6). Inputs: train_ds; target_ds; cfg.
    Outputs: point Dataset for target_ds."""
    inp = moana_inputs(train_ds)
    model = moana_fit(inp, np.arange(train_ds.sizes["sample"]), cfg)
    tgt = moana_inputs(target_ds)
    return point_dataset(target_ds, moana_point(model, tgt, np.arange(target_ds.sizes["sample"])))


def moana_published(ds):
    """Published (operational LUT) MOANA on ds (S4.4 item 3), operational PC
    mapping, raw floats (no NASA clamping). Inputs: ds.
    Outputs: point Dataset with the MOANA QC `flags` (sample,)."""
    r = run_moana(ds["wavelength"].values, ds["rrs"].values, sst=ds["sst"].values)
    out = point_dataset(ds, np.column_stack([r["pro"], r["syn"], r["apeuk"]]))
    return out.assign(flags=("sample", r["flags"]))


def adjusted_r2(r2, n, k):
    """Lange Eq. 10: 1 - (1 - R2)(n - 1)/(n - k - 1). Inputs: r2; n samples;
    k predictors. Outputs: float (NaN if n - k - 1 <= 0)."""
    dof = n - k - 1
    return 1 - (1 - r2) * (n - 1) / dof if dof > 0 else np.nan


def moana_fit_summary(model):
    """Selected predictors and in-sample adjusted R2 (Lange Eq. 10, on each
    taxon's response scale) of a retrained MOANA. Inputs: model.
    Outputs: dict taxon -> {k, names, r2_adj, n}; plus n_pc."""
    out = {t: {"k": len(m["names"]), "names": m["names"], "r2_adj": float(m["r2_adj"]),
               "n": m["n"]} for t, m in model["models"].items()}
    out["n_pc"] = int(model["n_pc"])
    return out


def lange_tables(path=LANGE_CSV):
    """Inputs: path. Outputs: DataFrame of the transcribed Lange tables."""
    return pd.read_csv(path, comment="#")


# --- Resolution robustness (S4.5) ---------------------------------------------------------------

def linear_weights(wl_src, centres):
    """Linear-interpolation weights: row c holds the two neighbouring source
    bands' weights, so W @ rrs equals np.interp (and resample_to_moana).
    Inputs: wl_src (w,) ascending nm; centres (c,) inside [wl_src[0],
    wl_src[-1]]. Outputs: (c, w) matrix, rows summing to 1."""
    if centres.min() < wl_src[0] or centres.max() > wl_src[-1]:
        raise ValueError("centres outside the source grid")
    j = np.clip(np.searchsorted(wl_src, centres, side="right") - 1, 0, wl_src.size - 2)
    f = (centres - wl_src[j]) / (wl_src[j + 1] - wl_src[j])
    W = np.zeros((centres.size, wl_src.size))
    W[np.arange(centres.size), j] = 1 - f
    W[np.arange(centres.size), j + 1] = f
    return W


def grid_centres(spec):
    """Band centres of a degraded grid. Inputs: spec (DEFAULT_VALID['grids']
    entry). Outputs: (c,) nm."""
    if spec["kind"] == "gaussian":
        return regular_grid(spec["spacing_nm"], 0.0, spec["start_nm"], 700.0)
    if spec["centres"] == "moana_lut":
        return np.arange(414.0, 660.0 + 1e-9, 2.0)
    return np.asarray(spec["centres"], float)


def degrade_spectrum(wl, rrs, sigma, spec):
    """One spectrum on a degraded grid, with sigma propagated and floored.
    Inputs: wl, rrs, sigma (w,) (non-finite bands ignored); spec.
    Outputs: (centres, rrs_new, sigma_new)."""
    ok = np.isfinite(rrs) & np.isfinite(sigma)
    wl, rrs, sigma = wl[ok], rrs[ok], sigma[ok]
    centres = grid_centres(spec)
    if spec["kind"] == "gaussian":
        return degrade(wl, rrs, sigma, spec["fwhm_nm"], centres, 400.0, 700.0)
    W = linear_weights(wl, centres)
    r_new = W @ rrs
    s_new, _ = sigma_rrs(r_new, np.sqrt((W ** 2) @ sigma ** 2), np.zeros_like(r_new), DEFAULT_PIPELINE)
    return centres, r_new, s_new


def degrade_dataset(ds, spec):
    """A4.1 dataset with rrs and sigma_rrs on a degraded grid; every other
    wavelength-dimensioned variable is dropped (prediction reads only rrs,
    sigma_rrs, wavelength and sst). Inputs: ds; spec. Outputs: Dataset."""
    rows = [degrade_spectrum(ds["wavelength"].values, r, s, spec)
            for r, s in zip(ds["rrs"].values, ds["sigma_rrs"].values)]
    centres = rows[0][0]
    keep = [v for v in ds.data_vars if "wavelength" not in ds[v].dims]
    out = ds[keep].drop_vars("wavelength", errors="ignore")
    wl_attrs = ds["wavelength"].attrs
    return out.assign_coords(wavelength=("wavelength", centres, wl_attrs)).assign(
        rrs=(("sample", "wavelength"), np.vstack([r[1] for r in rows]), ds["rrs"].attrs),
        sigma_rrs=(("sample", "wavelength"), np.vstack([r[2] for r in rows]), ds["sigma_rrs"].attrs))


def robustness_ratio(native, degraded):
    """|mu_degraded - mu_native| / sigma_total(native), per sample and taxon.
    Inputs: two prediction Datasets on the same samples. Outputs: (n, 3)."""
    return np.abs(degraded["mean"].values - native["mean"].values) / native["sigma"].values


def robustness_summary(native, degraded_by_grid, cfg=DEFAULT_VALID):
    """Median, 75th and 90th percentile of the ratio per grid and taxon, and
    the S4.5 verdict for the tested grids. Inputs: native; dict grid ->
    degraded predictions; cfg. Outputs: DataFrame (grid, taxon rows)."""
    rows = []
    for g, deg in degraded_by_grid.items():
        r = robustness_ratio(native, deg)
        for k, t in enumerate(TAXA):
            med = float(np.median(r[:, k]))
            rows.append({"grid": g, "taxon": t, "median": med,
                         "p75": float(np.percentile(r[:, k], 75)),
                         "p90": float(np.percentile(r[:, k], 90)),
                         "max_abs_dmu": float(np.max(np.abs(deg["mean"].values[:, k]
                                                            - native["mean"].values[:, k]))),
                         "passes": (med < cfg["robust_threshold"])
                         if g in cfg["robust_grids_tested"] else None})
    return pd.DataFrame(rows)


def degraded_cv(run_id, data, scheme, grid, cfg=DEFAULT_VALID):
    """Held-out predictions of a run with inputs on a degraded grid
    (cached as cv_<scheme>_<grid>). Inputs: run_id; data; scheme; grid
    (key of cfg['grids']); cfg. Outputs: Dataset."""
    spec = cfg["grids"][grid]
    return cached(cache_path(run_id, f"cv_{scheme}_{grid}", cfg),
                  lambda: cv_predictions(run_path(run_id), degrade_dataset(data["train"], spec), scheme, cfg),
                  cfg, key=json.dumps(spec, sort_keys=True))


# --- Transfer (S4.6) ----------------------------------------------------------------------------------

def transfer_predictions(data, cfg=DEFAULT_VALID):
    """Every S4.4 model on the transfer set: main's final/ model (cached),
    climatologies from all AMT24 labels (final/ standardisation and
    observed-only), MOANA retrained on all AMT24, published MOANA.
    Inputs: data ({'train', 'transfer'}); cfg. Outputs: dict model -> Dataset."""
    tr, rd = data["transfer"], run_path("main")
    return {"main": run_predictions("main", data, cfg)["transfer"],
            "climatology": climatology(tr, load_standardisation(os.path.join(rd, "final"))),
            "climatology_observed": climatology(tr, observed_statistics(data["train"])),
            "moana_retrained": moana_transfer(data["train"], tr, cfg),
            "moana_published": moana_published(tr)}


def subset(preds, ds, mask):
    """Restrict a dict of prediction Datasets and ds to samples where mask.
    Inputs: preds; ds; mask (n,) bool. Outputs: (preds, ds)."""
    idx = np.flatnonzero(mask)
    return {m: p.isel(sample=idx) for m, p in preds.items()}, ds.isel(sample=idx)


def transfer_groups(ds, min_n=10):
    """Sample groups for the S4.6 tables: pooled, each cruise, and the pooled
    Brewin QC strata (visual cloud and glint indices, stage 1 io.py) with at
    least min_n samples (approved, step 5). Inputs: ds; min_n.
    Outputs: dict label -> (n,) bool mask."""
    n = ds.sizes["sample"]
    groups = {"pooled": np.ones(n, bool)}
    groups.update({str(c): ds["cruise"].values == c for c in np.unique(ds["cruise"].values)})
    strata = {"cloud_not_mentioned": ds["cloud_index"].values == -1,
              "cloud_clear": ds["cloud_index"].values == 0,
              "cloud_overcast": ds["cloud_index"].values == 1,
              "glint_ok": ds["glint_index"].values == 0,
              "glint_problem": ds["glint_index"].values == 1}
    groups.update({k: m for k, m in strata.items() if m.sum() >= min_n})
    return groups


def transfer_table(preds, ds, cfg=DEFAULT_VALID):
    """Long S4.3 table for every model and transfer group (column 'scheme'
    holds the group label). Inputs: preds; ds; cfg. Outputs: DataFrame."""
    return pd.concat([long_table(*subset(preds, ds, m), g, cfg)
                      for g, m in transfer_groups(ds).items()], ignore_index=True)


# --- Attribution (S4.7) ------------------------------------------------------------------------------
# MOANA as a known answer, then Claude Fun. Stage 2's attribution module
# (S2.7) is used unchanged; this section only supplies MOANA as a black-box
# model and the analytic MOANA Jacobian.

MOANA_WAVE = np.arange(414.0, 660.0 + 1e-9, 2.0)


def moana_form(taxon, model=None):
    """MOANA for one taxon as (V, centre, w, a0, b_sst, response): y = a0 +
    b_sst log10(SST) + ((standardise(R_lut) - centre) @ V) @ w, with y in
    cells mL-1 ('linear', Pro) or log10 ('log10'). Inputs: taxon ('pro',
    'syn', 'peuk'); model (train_moana dict) or None for the published LUT.
    Outputs: dict."""
    if model is None:
        lut = load_luts()
        a0, b, w = _coef_matrix(lut)["apeuk" if taxon == "peuk" else taxon]
        return {"V": lut["V"], "centre": 0.0, "w": w, "a0": a0, "b_sst": b or 0.0,
                "response": "linear" if taxon == "pro" else "log10"}
    m, pca = model["models"][taxon], model["pca"]
    w, b = np.zeros(pca["V"].shape[1]), 0.0
    for name, c in zip(m["names"], m["coef"][1:]):
        if name == "logSST":
            b = c
        else:
            w[int(name[1:]) - 1] = c
    return {"V": pca["V"], "centre": pca["mean"], "w": w, "a0": m["coef"][0], "b_sst": b,
            "response": m["response"]}


def moana_eval(form, rrs_lut, sst=None):
    """MOANA output on its native scale; without sst, the spectral part only
    (SST enters additively, so it drops out of every attribution).
    Inputs: form; rrs_lut (n, 124); sst (n,) or None. Outputs: (n,)."""
    u = (standardize(rrs_lut) - form["centre"]) @ form["V"]
    y = form["a0"] + u @ form["w"]
    return y if sst is None else y + form["b_sst"] * np.log10(sst)


def moana_jacobian(form, rrs_lut):
    """Analytic Jacobian of MOANA's native-scale output with respect to Rrs on
    the LUT grid, through standardise -> project -> evaluate (moana_design
    3): with g = V w and r' the standardised spectrum (N - 1 sd),
    J = [g - mean(g) - r' (g . r')/(N - 1)] / sd. It satisfies sum J = 0 and
    sum J * Rrs = 0 (S4.7). Inputs: form; rrs_lut (n, 124).
    Outputs: (n, 124) in output units per sr-1."""
    n = rrs_lut.shape[1]
    sd = rrs_lut.std(axis=1, ddof=1, keepdims=True)
    r = standardize(rrs_lut)
    g = form["V"] @ form["w"]
    return (g[None] - g.mean() - r * (r @ g)[:, None] / (n - 1)) / sd


def to_log10_jacobian(form, J, y):
    """Jacobian of log10 output: unchanged for log10 responses; J / (y ln 10)
    for linear Pro (NaN where y <= 0). Inputs: form; J (n, w); y (n,) native
    output. Outputs: (n, w)."""
    if form["response"] == "log10":
        return J
    return np.where(y[:, None] > 0, J / (np.where(y > 0, y, 1.0)[:, None] * np.log(10.0)), np.nan)


def native_jacobian(J_lut, wl_native):
    """Chain through Stage 1's linear resampler: J_native = J_lut @ W.
    Inputs: J_lut (n, 124); wl_native (w,). Outputs: (n, w)."""
    return J_lut @ linear_weights(wl_native, MOANA_WAVE)


def moana_token_forward(forms, wl_tokens, s_R):
    """MOANA's spectral part as a differentiable black box on Claude Fun's
    token inputs (S4.7 known answer): Rrs = tokens[..., 0] * s_R at the
    token wavelengths, which must be one full grid shared by every sample.
    Inputs: forms (Pro, Syn, Peuk moana_form dicts); wl_tokens (T,); s_R.
    Outputs: forward(dict) -> (B, 3) tf tensor, native scale."""
    import tensorflow as tf
    W = tf.constant(linear_weights(wl_tokens, MOANA_WAVE).T, tf.float64)          # (T, 124)
    g = [f["V"] @ f["w"] for f in forms]
    G = tf.constant(np.stack(g, axis=1), tf.float64)                              # (124, 3)
    c0 = tf.constant([f["a0"] - np.dot(np.broadcast_to(f["centre"], gi.shape), gi)
                      for f, gi in zip(forms, g)], tf.float64)
    n = len(MOANA_WAVE)

    def forward(x):
        rl = tf.cast(x["tokens"][..., 0], tf.float64) * s_R @ W
        m = tf.reduce_mean(rl, axis=1, keepdims=True)
        sd = tf.sqrt(tf.reduce_sum((rl - m) ** 2, axis=1, keepdims=True) / (n - 1))
        return tf.cast(c0 + ((rl - m) / sd) @ G, tf.float32)
    return forward


def moana_window_occlusion(forms, x, s_R, starts, width, hi):
    """Stage 2 occlusion with MOANA as the model: deleted tokens are bridged
    by MOANA's own linear interpolation (np.interp, constant beyond the
    remaining bands). Outputs on the native scale, sigma fixed at 1.
    Inputs: forms; x (prepare_inputs dict); s_R; starts; width; hi.
    Outputs: occlusion_maps Dataset (dsigma identically 0)."""
    def fn(xx):
        out = np.empty((len(xx["mask"]), 3))
        for i, (tok, m, wl) in enumerate(zip(xx["tokens"], xx["mask"], xx["wavelength"])):
            r = np.interp(MOANA_WAVE, wl[m], tok[m, 0] * s_R)[None]
            out[i] = [moana_eval(f, r)[0] for f in forms]
        return out, np.ones_like(out)
    return A.occlusion_maps(fn, x, starts, width, None, hi)


def first_order_occlusion(forms, x, s_R, starts, width, hi):
    """First-order (Jacobian) prediction of each window's occlusion effect:
    J(R) . (R_bridged - R) on the LUT grid, the known answer for occlusion.
    Inputs: as moana_window_occlusion. Outputs: (W, B, 3)."""
    out = np.zeros((len(starts), len(x["mask"]), 3))
    for i, (tok, m, wl) in enumerate(zip(x["tokens"], x["mask"], x["wavelength"])):
        r0 = np.interp(MOANA_WAVE, wl[m], tok[m, 0] * s_R)
        J = [moana_jacobian(f, r0[None])[0] for f in forms]
        for k, a in enumerate(starts):
            xo, n = A.occlude({kk: v[i:i + 1] for kk, v in x.items()}, a, width, hi)
            if not n.any():
                continue
            mm = xo["mask"][0]
            d = np.interp(MOANA_WAVE, wl[mm], tok[mm, 0] * s_R) - r0
            out[k, i] = [Jt @ d for Jt in J]
    return out


def randomise_head(model, seed):
    """S4.7 randomisation check: copy of the head weights replaced by a fresh
    initialisation (encoder kept), in place. Inputs: model; seed.
    Outputs: model."""
    fresh = build_model(dict(model.cf_config, seed=seed))
    for lt, lf in zip(variational_layers(model), variational_layers(fresh)):
        for (mt, rt), (mf, rf) in zip(A._mean_and_rho(lt), A._mean_and_rho(lf)):
            mt.assign(mf)
            rt.assign(rf)
    return model


def density_on_grid(ig, grid):
    """IG density mapped onto a fixed wavelength grid (tokens matched by
    wavelength). Inputs: model_integrated_gradients Dataset; grid (G,) nm.
    Outputs: (D, S, G, 3), NaN where a sample has no token at that band."""
    wl, den = ig["wavelength"].values, ig["density"].values
    out = np.full(den.shape[:2] + (grid.size, 3), np.nan)
    for s_, row in enumerate(wl):
        ok = np.isfinite(row)
        j = np.searchsorted(grid, row[ok])
        hit = (j < grid.size) & np.isclose(grid[np.minimum(j, grid.size - 1)], row[ok])
        out[:, s_, j[hit]] = den[:, s_, np.flatnonzero(ok)[hit]]
    return out


def cf_fold_attribution(fold_dir, ds_held, ds_train, randomised=False, attr=A.DEFAULT_ATTR):
    """Occlusion and IG of one fold model on its held-out samples (S4.7),
    baseline = the training fold's mean spectrum. Inputs: fold_dir;
    ds_held; ds_train; randomised (False; 'head' or True: head
    re-initialised, S4.7; 'all': untrained model, encoder too, an extra
    diagnostic as in Stage 2); attr. Outputs: (occlusion Dataset, IG Dataset)."""
    model, st = load_model(fold_dir), load_standardisation(fold_dir)
    if randomised == "all":
        model = build_model(dict(model.cf_config, seed=model.cf_config["seed"] + 1000))
    elif randomised:
        randomise_head(model, model.cf_config["seed"] + 1000)
    occ = A.model_occlusion(model, ds_held, st, attr)
    ig = A.model_integrated_gradients(model, ds_held, st, A.mean_spectrum(ds_train), attr)
    return occ, ig


def cf_attribution_maps(run_dir, ds, scheme, grid, randomised=False, attr=A.DEFAULT_ATTR):
    """Held-out attribution maps of every fold (S4.7). Inputs: run_dir; ds
    (AMT24); scheme; grid (wavelengths for IG density); randomised; attr.
    Outputs: Dataset: ig_density (draw, sample, wavelength, taxon) per nm;
    occ_dmu, occ_dsigma (window, sample, taxon); ig_delta, ig_sum
    (draw, sample, taxon); fold (sample)."""
    parts = []
    for name, held in fold_list(run_dir, scheme):
        tr, idx = fold_indices(ds, held)
        occ, ig = cf_fold_attribution(os.path.join(run_dir, name), ds.isel(sample=idx),
                                      ds.isel(sample=tr), randomised, attr)
        parts.append(xr.Dataset(
            {"ig_density": (("draw", "sample", "wavelength", "taxon"), density_on_grid(ig, grid)),
             "ig_delta": (("draw", "sample", "taxon"), ig["delta"].values),
             "ig_sum": (("draw", "sample", "taxon"), ig["sum_attr"].values),
             "occ_dmu": (("window", "sample", "taxon"), occ["dmu"].values),
             "occ_dsigma": (("window", "sample", "taxon"), occ["dsigma"].values),
             "fold": ("sample", np.full(idx.size, name)), "sample_index": ("sample", idx)},
            coords={"wavelength": grid, "window": occ["window"].values, "taxon": list(TAXA)}))
    return xr.concat(parts, dim="sample").sortby("sample_index")


def moana_known_answer(ds, s_R, model_cfg, attr=A.DEFAULT_ATTR):
    """S4.7 known-answer check: Stage 2's IG and occlusion applied to MOANA
    (retrained on all of ds, and published) as a black box, against the
    analytic Jacobian. Criteria (approved, step 6): IG vs local J*dRrs, median
    per-sample correlation over the bands feeding 414-660 nm > 0.9;
    occlusion's top-3 windows (mean |dmu|) among the Jacobian first-order
    top-5. Inputs: ds (full-grid spectra, e.g. AMT24); s_R; model_cfg;
    attr. Outputs: (summary dict source -> taxon -> numbers and passes,
    maps dict source -> arrays for plotting)."""
    x = prepare_inputs(ds, {"s_R": s_R, "sst_mean": 0.0, "sst_std": 1.0}, model_cfg)
    wl = x["wavelength"][0]
    if not (x["mask"].all() and np.allclose(x["wavelength"], wl[None])):
        raise ValueError("known answer needs one full token grid for every sample")
    base = A.baseline_tokens(x, A.mean_spectrum(ds), s_R)
    R, R0 = x["tokens"][..., 0] * s_R, base[..., 0] * s_R
    Wt = linear_weights(wl, MOANA_WAVE)
    use = Wt.sum(axis=0) > 0
    starts = A.window_starts(model_cfg, attr)
    inp = moana_inputs(ds)
    sources = {"retrained": moana_fit(inp, np.arange(ds.sizes["sample"])), "published": None}
    summary, maps = {}, {}
    for src, mod in sources.items():
        forms = [moana_form(t, mod) for t in TAXA]
        ig, delta = A.integrated_gradients(moana_token_forward(forms, wl, s_R), x, base,
                                           attr["ig_steps"], attr["ig_chunk"])
        occ = moana_window_occlusion(forms, x, s_R, starts, attr["window_nm"], model_cfg["wl_range_nm"][1])
        fo = first_order_occlusion(forms, x, s_R, starts, attr["window_nm"], model_cfg["wl_range_nm"][1])
        jl = np.stack([native_jacobian(moana_jacobian(f, R @ Wt.T), wl) * (R - R0) for f in forms], -1)
        summary[src], maps[src] = {}, {"wavelength": wl, "ig": ig, "jdr": jl, "window": occ["window"].values,
                                       "occ": occ["dmu"].values, "first_order": fo}
        for k, t in enumerate(TAXA):
            r = np.array([np.corrcoef(ig[i, use, k], jl[i, use, k])[0, 1] for i in range(len(R))])
            a, b = np.abs(occ["dmu"].values[..., k]).mean(1), np.abs(fo[..., k]).mean(1)
            top3, top5 = set(np.argsort(a)[-3:]), set(np.argsort(b)[-5:])
            summary[src][t] = {
                "ig_corr_median": float(np.median(r)), "ig_corr_min": float(r.min()),
                "ig_mean_abs_map_corr": float(np.corrcoef(np.abs(ig[:, use, k]).mean(0),
                                                          np.abs(jl[:, use, k]).mean(0))[0, 1]),
                "ig_completeness_max": float(np.max(np.abs(ig[..., k].sum(1) - delta[:, k])
                                                    / np.maximum(np.abs(delta[:, k]), 1e-30))),
                "occ_top3": sorted(float(occ["window"].values[j]) for j in top3),
                "first_order_top5": sorted(float(occ["window"].values[j]) for j in top5),
                "occ_vs_first_order_max_rel": float(np.abs(occ["dmu"].values[..., k] - fo[..., k]).max()
                                                    / np.abs(fo[..., k]).max()),
                "pass_ig": bool(np.median(r) > 0.9), "pass_occlusion": bool(top3 <= top5)}
    return summary, maps


def moana_overlay(run_dir, ds, scheme, grid, model_cfg):
    """MOANA's analytic sensitivity on the same held-out samples and
    baselines as the Claude Fun maps: log10 J(Rrs) * (Rrs - fold training
    mean) per nm, published and fold-retrained MOANA (S4.7 overlay).
    Inputs: run_dir; ds; scheme; grid (full token grid, nm); model_cfg.
    Outputs: dict source -> (n, G, 3), NaN where Pro <= 0."""
    Wt = linear_weights(grid, MOANA_WAVE)
    sp = np.gradient(grid)
    inp = moana_inputs(ds)
    out = {"published": np.full((ds.sizes["sample"], grid.size, 3), np.nan)}
    out["retrained"] = out["published"].copy()
    for name, held in fold_list(run_dir, scheme):
        tr, idx = fold_indices(ds, held)
        bwl, bR = A.mean_spectrum(ds.isel(sample=tr))
        R = np.vstack([np.interp(grid, ds["wavelength"].values, r) for r in ds["rrs"].values[idx]])
        dR = R - np.interp(grid, bwl, bR)[None]
        rl = R @ Wt.T
        for src, mod in (("published", None), ("retrained", moana_fit(inp, tr))):
            for k, t in enumerate(TAXA):
                f = moana_form(t, mod)
                J = to_log10_jacobian(f, moana_jacobian(f, rl), moana_eval(f, rl, inp["sst"][idx]))
                out[src][idx, :, k] = native_jacobian(J, grid) * dR / sp[None]
    return out


def summarise_maps(maps):
    """Per-taxon summaries of cf_attribution_maps over held-out samples.
    Inputs: maps Dataset. Outputs: dict of arrays: ig_abs (G, 3) mean |mean
    over draws of density|, ig_lo / ig_hi (16th / 84th percentile over
    samples), ig_draw_sd (G, 3) mean over samples of the sd over draws,
    ig_fold_corr (S, 3) correlation of each held-out sample's |map| with
    the mean |map| (shape stability across folds; signs are not compared,
    since a sample's sign follows the sign of its difference from the
    baseline),
    occ_abs, occ_lo, occ_hi (W, 3) of |dmu|, dsig (W, 3) mean dsigma,
    completeness_max (3,)."""
    d = maps["ig_density"].values                                   # (D, S, G, 3)
    per = d.mean(axis=0)                                            # (S, G, 3)
    occ = np.abs(maps["occ_dmu"].values)                            # (W, S, 3)
    delta, ssum = maps["ig_delta"].values, maps["ig_sum"].values
    ok = np.abs(delta) >= 0.01
    comp = [float(np.max(np.abs(ssum[..., k][ok[..., k]] - delta[..., k][ok[..., k]])
                         / np.abs(delta[..., k][ok[..., k]]))) if ok[..., k].any() else np.nan
            for k in range(3)]
    return {"ig_abs": np.nanmean(np.abs(per), axis=0),
            "ig_lo": np.nanpercentile(np.abs(per), 16, axis=0),
            "ig_hi": np.nanpercentile(np.abs(per), 84, axis=0),
            "ig_draw_sd": np.nanmean(d.std(axis=0), axis=0),
            "ig_fold_corr": np.array([[np.corrcoef(np.abs(per[i, :, k]), np.nanmean(np.abs(per[..., k]), 0))[0, 1]
                                       for k in range(3)] for i in range(per.shape[0])]),
            "occ_abs": occ.mean(axis=1), "occ_lo": np.percentile(occ, 16, axis=1),
            "occ_hi": np.percentile(occ, 84, axis=1),
            "dsig": maps["occ_dsigma"].values.mean(axis=1), "completeness_max": np.array(comp)}


def map_similarity(a, b):
    """Correlation and median magnitude ratio of two mean-|IG| maps per
    taxon (trained vs randomised). Inputs: (G, 3) arrays.
    Outputs: dict corr (3,), ratio (3,) = median a / median b."""
    return {"corr": np.array([np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(3)]),
            "ratio": np.nanmedian(a, axis=0) / np.nanmedian(b, axis=0)}


# --- Paired comparison against a reference model -------------------------------------------------

def per_sample_scores(pred, labels, cfg=DEFAULT_VALID):
    """Per-sample NLL and CRPS on observed labels (NaN elsewhere) and joint
    NLL on fully observed samples (NaN elsewhere).
    Inputs: pred (with mean, sigma, cov_total); labels; cfg.
    Outputs: dict nll, crps (n, 3); joint_nll (n,)."""
    mu, sig, o = pred["mean"].values, scoring_sigma(pred, labels, cfg), labels["obs"]
    y = np.where(o, labels["y"], mu)
    nll = np.where(o, gaussian_nll(y, mu, sig), np.nan)
    crps = np.where(o, crps_gaussian(y, mu, sig), np.nan)
    full = o.all(axis=1)
    cov = pred["cov_total"].values[full].copy()
    if cfg["counting_noise"]:
        cov = cov + labels["count_var"][full][:, :, None] * np.eye(3)
    jn = np.full(o.shape[0], np.nan)
    jn[full] = joint_nll(labels["y"][full], mu[full], cov)
    return {"nll": nll, "crps": crps, "joint_nll": jn}


def abs_log_error(pred, labels):
    """|log10(point) - y| on observed labels; NaN elsewhere and where the
    point prediction is not positive. Inputs: pred; labels. Outputs: (n, 3)."""
    pt = point_prediction(pred)
    ok = labels["obs"] & (pt > 0)
    return np.where(ok, np.abs(np.log10(np.where(ok, pt, 1.0)) - np.where(ok, labels["y"], 0.0)), np.nan)


def paired_differences(preds, ref, ds, cfg=DEFAULT_VALID):
    """Mean per-sample score difference (model - ref) with its standard error
    over samples: separates real differences from station-to-station
    scatter (approved, step 3). Absolute log10 error ('abserr_<taxon>', the
    per-sample term of MAE) for every model; NLL, CRPS and joint NLL for
    models with a predictive distribution. Pairs where either value is
    undefined (MOANA's non-positive Pro) are dropped.
    Inputs: preds (model -> Dataset); ref (model name); ds; cfg.
    Outputs: DataFrame with model, score ('nll_pro', ..., 'crps_peuk',
    'joint_nll'), diff, se, n."""
    labels = observed_log10(ds)
    base = per_sample_scores(preds[ref], labels, cfg)
    base_err = abs_log_error(preds[ref], labels)
    rows = []
    for m, p in preds.items():
        if m == ref:
            continue
        err = abs_log_error(p, labels)
        cols = [(f"abserr_{t}", err[:, k] - base_err[:, k]) for k, t in enumerate(TAXA)]
        if "cov_total" in p:
            sc = per_sample_scores(p, labels, cfg)
            cols += [(f"{s}_{t}", sc[s][:, k] - base[s][:, k]) for s in ("nll", "crps")
                     for k, t in enumerate(TAXA)] + [("joint_nll", sc["joint_nll"] - base["joint_nll"])]
        for name, d in cols:
            d = d[np.isfinite(d)]
            rows.append({"model": m, "score": name, "diff": d.mean(),
                         "se": d.std(ddof=1) / np.sqrt(d.size), "n": d.size})
    return pd.DataFrame(rows)


# --- SST permutation importance (S4.3) ----------------------------------------------------------

def sst_permutations(n, cfg=DEFAULT_VALID):
    """Inputs: n samples; cfg. Outputs: (n_perm, n) index arrays; row p
    gives sample i the SST of sample perms[p, i]."""
    rng = np.random.default_rng(cfg["perm_seed"])
    return np.stack([rng.permutation(n) for _ in range(cfg["n_perm"])])


def permuted_predictions(run_dir, ds, scheme, perms, cfg=DEFAULT_VALID):
    """Held-out predictions with SST permuted across all held-out samples
    (every sample of ds is held out once per scheme). Each fold model sees
    its own samples' spectra with other samples' SST, all permutations in
    one batch. Inputs: run_dir; ds; scheme; perms (P, n); cfg.
    Outputs: dict mean, sigma (P, n, 3) log10."""
    P, n = perms.shape
    mean, sigma = np.empty((P, n, 3)), np.empty((P, n, 3))
    sst = ds["sst"].values
    for name, held in fold_list(run_dir, scheme):
        _, idx = fold_indices(ds, held)
        rep = ds.isel(sample=np.tile(idx, P)).copy(deep=True)
        rep["sst"].values[:] = np.concatenate([sst[perms[p, idx]] for p in range(P)])
        pr = predict_dir(os.path.join(run_dir, name), rep, cfg["T"])
        mean[:, idx] = pr["mean"].values.reshape(P, idx.size, 3)
        sigma[:, idx] = pr["sigma"].values.reshape(P, idx.size, 3)
    return {"mean": mean, "sigma": sigma}


def sst_importance(base, permuted, ds, cfg=DEFAULT_VALID):
    """Permutation importance per taxon: change in mean NLL and in MAE
    (multiplicative factor) on observed labels, permuted minus intact.
    Inputs: base (cv_predictions Dataset); permuted (permuted_predictions);
    ds; cfg. Outputs: DataFrame indexed by taxon with dnll_mean, dnll_sd,
    dmae_mean, dmae_sd, frac_worse (share of permutations with higher NLL)."""
    labels = observed_log10(ds)
    cnt = labels["count_var"] if cfg["counting_noise"] else 0.0

    def scores(mean, sigma):
        sig = np.sqrt(sigma ** 2 + cnt)
        o = labels["obs"]
        nll = [gaussian_nll(labels["y"][o[:, k], k], mean[o[:, k], k], sig[o[:, k], k]).mean()
               for k in range(3)]
        mae = [point_metrics(10.0 ** mean[:, k], labels["y"][:, k], "log10")["mae"] for k in range(3)]
        return np.array(nll), np.array(mae)

    nll0, mae0 = scores(base["mean"].values, base["sigma"].values)
    per = [scores(m, s) for m, s in zip(permuted["mean"], permuted["sigma"])]
    dnll = np.array([p[0] for p in per]) - nll0
    dmae = np.array([p[1] for p in per]) - mae0
    return pd.DataFrame({"dnll_mean": dnll.mean(0), "dnll_sd": dnll.std(0, ddof=1),
                         "dmae_mean": dmae.mean(0), "dmae_sd": dmae.std(0, ddof=1),
                         "frac_worse": (dnll > 0).mean(0)}, index=list(TAXA))


# --- Tables -----------------------------------------------------------------------------------

def same_folds(run_dirs, scheme):
    """S4.2: every model is scored on identical folds. Inputs: run_dirs
    (list); scheme. Outputs: None; raises ValueError if any run's folds.json
    differs from the first one's for this scheme."""
    ref = load_folds(run_dirs[0])[0][scheme]
    for rd in run_dirs[1:]:
        if load_folds(rd)[0].get(scheme) != ref:
            raise ValueError(f"{rd}: {scheme} folds differ from {run_dirs[0]}")


def has_scheme(run_dir, scheme):
    """True if run_dir holds a trained model for every fold of scheme
    (ablations list both schemes in folds.json but train LOSO only, S3.5).
    Inputs: run_dir; scheme. Outputs: bool."""
    if not os.path.isfile(os.path.join(run_dir, "folds.json")):
        return False
    if scheme not in load_folds(run_dir)[0]:
        return False
    return all(os.path.isfile(os.path.join(run_dir, name, "model.weights.h5"))
               for name, _ in fold_list(run_dir, scheme))


def cv_model_predictions(data, scheme, run_ids, cfg=DEFAULT_VALID):
    """Held-out predictions of every model on one fold scheme: the Stage 3
    runs that have this scheme (main and ablations, cached), the two
    climatologies and retrained MOANA, all on main's folds.
    Inputs: data ({'train', ...}); scheme; run_ids (runs to include, those
    on disk without the scheme are skipped); cfg.
    Outputs: dict model name -> Dataset, in ds sample order."""
    dirs = {r: run_path(r) for r in run_ids if has_scheme(run_path(r), scheme)}
    same_folds(list(dirs.values()), scheme)
    ds, main = data["train"], dirs["main"]
    out = {r: cached(cache_path(r, f"cv_{scheme}", cfg),
                     lambda d=d: cv_predictions(d, ds, scheme, cfg), cfg) for r, d in dirs.items()}
    out["climatology"] = climatology_cv(main, ds, scheme)
    out["climatology_observed"] = climatology_observed_cv(main, ds, scheme)
    out["moana_retrained"] = moana_cv(main, ds, scheme, cfg)
    return out


def score_table(pred, ds, cfg=DEFAULT_VALID):
    """Per-taxon S4.3 scores for one prediction set; point metrics only for
    point-only predictions (MOANA).
    Inputs: pred (same samples as ds); ds (A4.1); cfg.
    Outputs: pandas DataFrame indexed by taxon."""
    labels = observed_log10(ds)
    if "sigma" not in pred:
        pt = point_prediction(pred)
        rows = {t: point_metrics(pt[:, k], labels["y"][:, k], cfg["r2_scale"][t])
                for k, t in enumerate(TAXA)}
    else:
        rows = {t: taxon_scores(pred, labels, k, cfg) for k, t in enumerate(TAXA)}
    return pd.DataFrame(rows).T


def long_table(preds, ds, scheme, cfg=DEFAULT_VALID):
    """All models' per-taxon scores plus joint scores (models with a
    predictive distribution) as one long table.
    Inputs: preds (model -> Dataset); ds; scheme; cfg.
    Outputs: DataFrame with columns model, scheme, taxon ('joint' for the
    joint row) and the metrics."""
    rows, labels = [], observed_log10(ds)
    for name, pred in preds.items():
        tab = score_table(pred, ds, cfg)
        rows += [dict(model=name, scheme=scheme, taxon=t, **tab.loc[t].to_dict()) for t in tab.index]
        if "cov_total" in pred:
            rows.append(dict(model=name, scheme=scheme, taxon="joint", **joint_scores(pred, labels, cfg)))
    return pd.DataFrame(rows)


# --- Known-distribution helper (tests and the step-1 PIT plot) --------------------------------

def gaussian_test_case(n, seed, sigma_scale=1.0):
    """Synthetic predictions with known calibration: mu ~ N(4, 1),
    sigma ~ U(0.1, 0.5), y = mu + sigma_scale * sigma * eps. sigma_scale = 1
    is correctly specified; > 1 means the stated sigma is too small.
    Inputs: n; seed; sigma_scale. Outputs: (y, mu, sigma) arrays (n,)."""
    rng = np.random.default_rng(seed)
    mu, sigma = rng.normal(4.0, 1.0, n), rng.uniform(0.1, 0.5, n)
    return mu + sigma_scale * sigma * rng.standard_normal(n), mu, sigma

