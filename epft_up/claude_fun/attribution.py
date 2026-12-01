"""Attribution methods (cf_design.md, S2.7). Owned by Stage 2; Stage 4 applies
them to real data (S4.7).

1. Band-window occlusion (primary): delete every token inside a sliding window
   (10 nm wide, 5 nm step) and record the change in the predictive mean and
   sigma, and in the NLL where labels exist.
2. Integrated gradients (secondary): attribution of mu_k to each token's r,
   from the training mean spectrum on the same lambda grid, 64 steps;
   completeness checked; divided by the local band spacing (per-nm density).
3. Pooling attention weights: a diagnostic only, not attribution.

Weight uncertainty: every map is computed for a set of fixed posterior weight
draws (the same draws for the intact and the perturbed spectrum, so Monte
Carlo noise cancels in the difference) and summarised over draws.
"""
from contextlib import contextmanager

import keras
import numpy as np
import tensorflow as tf
import xarray as xr
from keras import ops

from epft_up.claude_fun.algorithm import (TAXA, _head_forward, covariance, model_inputs,
                                          predictive_moments, prepare_inputs,
                                          set_weight_sampling, variational_layers)

DEFAULT_ATTR = {
    "window_nm": 10.0,      # S2.7 occlusion window width
    "step_nm": 5.0,         # S2.7 occlusion window step
    "ig_steps": 64,         # S2.7 integration steps (trapezoid, 65 points)
    # Step-6 choices: weight draws per map, and how many test spectra get
    # integrated gradients (it needs a backward pass per path point).
    "n_draws": 20,
    "ig_draws": 10,
    "ig_samples": 100,
    "chunk": 128,
    # Spectra per integrated-gradient pass: each carries 65 path points, and
    # attention memory grows as rows x T^2 (16 spectra needed > 4 GB).
    "ig_chunk": 4,
    "seed": 0,
}


# --- Fixed posterior weight draws ----------------------------------------------

def _mean_and_rho(layer):
    """Inputs: a variational layer. Outputs: list of (mean var, rho var) pairs."""
    if hasattr(layer, "kernel_mu"):
        return [(layer.kernel_mu, layer.kernel_rho), (layer.bias_mu, layer.bias_rho)]
    return [(layer.mu, layer.rho)]


def sample_weight_draws(model, n, seed=0):
    """n posterior draws of every variational weight, w = mu + softplus(rho) eps.
    Inputs: model; n; seed. Outputs: list of n lists of numpy arrays, in the
    order of _mean_and_rho over variational_layers(model)."""
    rng = np.random.default_rng(seed)
    pairs = [p for layer in variational_layers(model) for p in _mean_and_rho(layer)]
    draws = []
    for _ in range(n):
        draws.append([np.asarray(m) + np.log1p(np.exp(np.asarray(r)))
                      * rng.standard_normal(m.shape).astype(np.float32) for m, r in pairs])
    return draws


@contextmanager
def fixed_weights(model, draw):
    """Within the block the model is deterministic with the given weight draw
    (draw = None: posterior means). Restores the means and turns sampling back
    on afterwards. Inputs: model; draw (from sample_weight_draws) or None."""
    pairs = [p for layer in variational_layers(model) for p in _mean_and_rho(layer)]
    saved = [np.asarray(m) for m, _ in pairs]
    try:
        set_weight_sampling(model, False)
        if draw is not None:
            for (m, _), w in zip(pairs, draw):
                m.assign(w)
        yield model
    finally:
        for (m, _), w in zip(pairs, saved):
            m.assign(w)
        set_weight_sampling(model, True)


def _encoder(model):
    """Cached sub-model: inputs -> pooled h (deterministic, dropout off)."""
    if getattr(model, "_cf_encoder", None) is None:
        model._cf_encoder = keras.Model(model.input, model.get_layer("pool").output)
    return model._cf_encoder


def draw_outputs(model, x, draws, chunk=128):
    """mu and Sigma for each fixed weight draw; the encoder runs once.
    Inputs: model; x (prepare_inputs dict); draws (list, or [None] for the
    posterior mean); chunk. Outputs: mu (D, B, 3), cov (D, B, 3, 3),
    standardised units, numpy float64."""
    if model.cf_config["mc_dropout"]:
        raise ValueError("attribution assumes mc_dropout off (deterministic encoder)")
    xm = model_inputs(x)
    h = np.concatenate([np.asarray(_encoder(model)({k: v[a:a + chunk] for k, v in xm.items()},
                                                   training=False))
                        for a in range(0, len(xm["sst"]), chunk)])
    mus, covs = [], []
    for draw in draws:
        with fixed_weights(model, draw):
            o = _head_forward(model, ops.convert_to_tensor(h), ops.convert_to_tensor(xm["sst"]))
        mus.append(np.asarray(o["mu"], float))
        covs.append(np.asarray(covariance(o["sigma"], o["corr_chol"]), float))
    return np.stack(mus), np.stack(covs)


def predictive_log10(model, x, draws, standardisation, chunk=128):
    """Predictive mean and sigma_total in log10 units over the fixed draws.
    Inputs: model; x; draws; standardisation; chunk. Outputs: mean (B, 3),
    sigma (B, 3)."""
    s, m = np.asarray(standardisation["y_std"]), np.asarray(standardisation["y_mean"])
    mu, cov = draw_outputs(model, x, draws, chunk)
    mean, _, _, tot = predictive_moments(m + s * mu, cov * np.outer(s, s))
    return mean, np.sqrt(np.diagonal(tot, axis1=1, axis2=2))


# --- Occlusion -------------------------------------------------------------------

def window_starts(model_cfg, attr=DEFAULT_ATTR):
    """Inputs: model config (wl_range_nm); attr. Outputs: (W,) window starts,
    nm; windows [start, start + width) cover the model range."""
    lo, hi = model_cfg["wl_range_nm"]
    return np.arange(lo, hi - attr["window_nm"] + attr["step_nm"] / 2, attr["step_nm"])


def occlude(x, start, width, hi=None):
    """Inputs: x (prepare_inputs dict); window [start, start + width) nm,
    closed at the top when it ends at the model range's upper limit hi (so a
    700 nm band is occludable). Outputs: copy of x with tokens in the window
    masked out (deleted), and (B,) number of tokens deleted per sample."""
    wl = x["wavelength"]
    end = start + width
    top = (wl <= end) if (hi is not None and end >= hi) else (wl < end)
    hit = x["mask"] & (wl >= start) & top
    return dict(x, mask=x["mask"] & ~hit), hit.sum(axis=1)


def observed_labels_log10(ds):
    """Inputs: A4.1 Dataset. Outputs: (n, 3) log10 labels, NaN where censored
    or missing."""
    ab, cen = ds["abundance"].values, ds["censored"].values
    ok = np.isfinite(ab) & ~cen
    return np.where(ok, np.log10(np.where(ok, ab, 1.0)), np.nan)


def _nll(y, mean, sigma):
    """Per-taxon Gaussian NLL of observed labels (NaN where unobserved)."""
    return 0.5 * np.log(2 * np.pi) + np.log(sigma) + 0.5 * ((y - mean) / sigma) ** 2


def occlusion_maps(moments_fn, x, starts, width, y=None, hi=None):
    """Band-window occlusion (S2.7) with any predictive function.
    Inputs: moments_fn(x) -> (mean (B, 3), sigma (B, 3)) in log10 units;
    x (prepare_inputs dict); starts (W,) nm; width nm; y ((B, 3) log10
    labels with NaN, or None); hi (model range top, nm). Outputs: xarray.Dataset with dmu, dsigma, dnll
    (window, sample, taxon) = occluded minus intact, and n_deleted
    (window, sample)."""
    mean0, sig0 = moments_fn(x)
    dmu, dsig, dnll, ndel = [], [], [], []
    for a in starts:
        xo, n = occlude(x, a, width, hi)
        mean, sig = (mean0, sig0) if not n.any() else moments_fn(xo)
        dmu.append(mean - mean0)
        dsig.append(sig - sig0)
        ndel.append(n)
        if y is not None:
            dnll.append(_nll(y, mean, sig) - _nll(y, mean0, sig0))
    w, s, t = ("window", "sample", "taxon")
    out = xr.Dataset({"dmu": ((w, s, t), np.stack(dmu)), "dsigma": ((w, s, t), np.stack(dsig)),
                      "n_deleted": ((w, s), np.stack(ndel))},
                     coords={"window": starts + width / 2, "taxon": list(TAXA)})
    if y is not None:
        out["dnll"] = ((w, s, t), np.stack(dnll))
    out["window"].attrs.update(units="nm", long_name="window centre", width_nm=width)
    return out


def model_occlusion(model, ds, standardisation, attr=DEFAULT_ATTR, draws=None):
    """Occlusion maps of a Claude Fun model, summarised over fixed weight draws
    (S2.7). Inputs: model; ds (A4.1); standardisation; attr; draws (default:
    attr['n_draws'] new draws). Outputs: occlusion_maps Dataset (log10 units;
    dsigma of the total predictive sigma)."""
    draws = sample_weight_draws(model, attr["n_draws"], attr["seed"]) if draws is None else draws
    x = prepare_inputs(ds, standardisation, model.cf_config)
    fn = lambda xx: predictive_log10(model, xx, draws, standardisation, attr["chunk"])  # noqa: E731
    starts = window_starts(model.cf_config, attr)
    return occlusion_maps(fn, x, starts, attr["window_nm"], observed_labels_log10(ds),
                          hi=model.cf_config["wl_range_nm"][1])



# --- Integrated gradients ---------------------------------------------------------

def mean_spectrum(ds):
    """Training-fold mean Rrs per wavelength (the S2.7 baseline).
    Inputs: A4.1 Dataset (the training fold). Outputs: (wl, mean Rrs) over
    wavelengths with at least one finite value."""
    import warnings
    with warnings.catch_warnings():                       # all-NaN columns are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(ds["rrs"].values, axis=0)
    ok = np.isfinite(m)
    return ds["wavelength"].values[ok], m[ok]


def baseline_tokens(x, baseline, s_R):
    """Tokens with r replaced by the baseline spectrum interpolated at each
    token's lambda (same grid as the sample; u and lambda features unchanged).
    Inputs: x; baseline (wl, rrs); s_R. Outputs: (B, T, F) float32."""
    tok = x["tokens"].copy()
    r0 = np.interp(np.nan_to_num(x["wavelength"]), baseline[0], baseline[1]) / s_R
    tok[..., 0] = np.where(x["mask"], r0, 0.0)
    return tok


def integrated_gradients(forward, x, base_tokens, steps=64, chunk=4):
    """Integrated gradients of mu_k with respect to each token's r (S2.7),
    trapezoid rule over steps intervals on the straight path from the
    baseline. Inputs: forward(dict) -> mu tensor (B, 3), the dict holding
    tokens, mask, sst, wavelength; x (prepare_inputs dict); base_tokens
    (B, T, F); steps; chunk (samples per pass). Outputs: attr (B, T, 3),
    zero at padding; delta (B, 3) = mu(x) - mu(baseline)."""
    alpha = np.linspace(0.0, 1.0, steps + 1).astype(np.float32)
    wts = np.full(steps + 1, 1.0 / steps, np.float32)
    wts[[0, -1]] *= 0.5
    attr, delta = [], []
    for a in range(0, len(x["sst"]), chunk):
        sl = slice(a, a + chunk)
        tok, b = x["tokens"][sl], base_tokens[sl]
        c = len(tok)
        path = b[None] + alpha[:, None, None, None] * (tok - b)[None]       # (S+1, c, T, F)
        rep = lambda v: np.broadcast_to(v[None], (steps + 1,) + v.shape).reshape(  # noqa: E731
            ((steps + 1) * c,) + v.shape[1:])
        xp = {"tokens": tf.constant(path.reshape((-1,) + tok.shape[1:])),
              "mask": tf.constant(rep(x["mask"][sl])), "sst": tf.constant(rep(x["sst"][sl])),
              "wavelength": tf.constant(rep(x["wavelength"][sl]).astype(np.float32))}
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(xp["tokens"])
            mu = tf.reshape(forward(xp), (steps + 1, c, 3))
            # Rows are independent spectra, so the gradient of the sum over
            # rows gives each row's own gradient. Slicing must happen inside
            # the tape to be recorded.
            targets = [tf.reduce_sum(mu[..., k]) for k in range(3)]
        g = np.stack([tape.gradient(targets[k], xp["tokens"]).numpy()[..., 0]
                      for k in range(3)], axis=-1).reshape(steps + 1, c, -1, 3)
        del tape
        avg = np.tensordot(wts, g, axes=(0, 0))                             # (c, T, 3)
        diff = (tok[..., 0] - b[..., 0])[..., None]
        attr.append(np.where(x["mask"][sl][..., None], avg * diff, 0.0))
        delta.append(mu[-1].numpy() - mu[0].numpy())
    return np.concatenate(attr), np.concatenate(delta)


def local_spacing(wavelength, mask):
    """Width each token stands for: half the distance between its neighbours
    (one-sided at the ends), so dropped bands widen their neighbours.
    Inputs: wavelength (B, T) nm, ascending within the mask; mask (B, T).
    Outputs: (B, T) nm, NaN at padding."""
    out = np.full(wavelength.shape, np.nan)
    for i in range(len(mask)):
        w = wavelength[i, mask[i]]
        if w.size == 1:
            out[i, mask[i]] = 1.0
            continue
        e = np.concatenate([[w[0] - (w[1] - w[0]) / 2], (w[1:] + w[:-1]) / 2,
                            [w[-1] + (w[-1] - w[-2]) / 2]])
        out[i, mask[i]] = np.diff(e)
    return out


def model_integrated_gradients(model, ds, standardisation, baseline, attr=DEFAULT_ATTR,
                               draws=None):
    """Integrated-gradient maps of a Claude Fun model over fixed weight draws.
    Inputs: model; ds (A4.1; the first attr['ig_samples'] samples are used);
    standardisation; baseline (mean_spectrum of the training fold); attr;
    draws (default attr['ig_draws'] new draws). Outputs: xarray.Dataset with
    attr and density (draw, sample, token, taxon), log10 units and log10 per
    nm; delta and sum_attr (draw, sample, taxon); wavelength (sample, token)."""
    draws = sample_weight_draws(model, attr["ig_draws"], attr["seed"]) if draws is None else draws
    ds = ds.isel(sample=slice(0, attr["ig_samples"]))
    x = prepare_inputs(ds, standardisation, model.cf_config)
    base = baseline_tokens(x, baseline, standardisation["s_R"])
    s = np.asarray(standardisation["y_std"])
    forward = lambda xx: model(model_inputs(xx), training=False)["mu"]  # noqa: E731
    A, D = [], []
    for draw in draws:
        with fixed_weights(model, draw):
            a, d = integrated_gradients(forward, x, base, attr["ig_steps"], attr["ig_chunk"])
        A.append(a * s), D.append(d * s)
    A, D = np.stack(A), np.stack(D)
    width = local_spacing(x["wavelength"], x["mask"])
    dims = ("draw", "sample", "token", "taxon")
    return xr.Dataset(
        {"attr": (dims, A, {"units": "log10(cells mL-1)"}),
         "density": (dims, A / np.where(np.isfinite(width), width, np.inf)[None, ..., None],
                     {"units": "log10(cells mL-1) nm-1"}),
         "delta": (("draw", "sample", "taxon"), D), "sum_attr": (("draw", "sample", "taxon"),
                                                                 A.sum(axis=2)),
         "wavelength": (("sample", "token"), x["wavelength"]),
         "spacing": (("sample", "token"), width)},
        coords={"taxon": list(TAXA)})


def completeness_error(ig, floor=0.01):
    """Relative completeness error |sum attr - delta| / |delta| (S2.7), only
    where |delta| >= floor (log10 units) so near-zero differences do not
    divide by ~0. Inputs: model_integrated_gradients Dataset; floor.
    Outputs: 1-D array of relative errors."""
    d, s = ig["delta"].values, ig["sum_attr"].values
    ok = np.abs(d) >= floor
    return np.abs(s[ok] - d[ok]) / np.abs(d[ok])


def binned_density(ig, edges):
    """Mean IG density per lambda bin over draws, samples and tokens.
    Inputs: model_integrated_gradients Dataset; edges (nm). Outputs: dict of
    (n_bins, 3) arrays 'mean_abs', 'mean', and 'draw_sd' (sd over draws of
    the per-draw mean_abs)."""
    wl, den = ig["wavelength"].values, ig["density"].values          # (S,T), (D,S,T,3)
    idx = np.digitize(wl, edges) - 1
    nb = len(edges) - 1
    per_draw = np.full((den.shape[0], nb, 3), np.nan)
    signed = np.full((nb, 3), np.nan)
    for j in range(nb):
        sel = (idx == j) & np.isfinite(wl)
        if sel.any():
            v = den[:, sel, :]                                          # (D, n, 3)
            per_draw[:, j] = np.abs(v).mean(axis=1)
            signed[j] = v.mean(axis=(0, 1))
    return {"mean_abs": per_draw.mean(axis=0), "mean": signed, "draw_sd": per_draw.std(axis=0)}


# --- Attention diagnostic ---------------------------------------------------------

def pooling_attention(model, x, chunk=128):
    """Seed-query pooling weights per token, averaged over heads (S2.7: a
    diagnostic, not attribution). Inputs: model; x; chunk. Outputs: (B, T),
    zero at padding, each row summing to 1."""
    out = []
    for a in range(0, len(x["sst"]), chunk):
        xc = {k: v[a:a + chunk] for k, v in model_inputs(x).items()}
        h = model.get_layer("token_mlp_2")(model.get_layer("token_mlp_1")(xc["tokens"]))
        attn = model.get_layer("key_mask")(xc["mask"])
        for b in range(model.cf_config["n_blocks"]):
            h = model.get_layer(f"block_{b}")(h, attn, training=False)
        h = model.get_layer("final_ln")(h)
        _, scores = model.get_layer("pool")(h, attn, return_scores=True)
        out.append(np.asarray(scores).mean(axis=1)[:, 0, :])
    return np.concatenate(out) * x["mask"]
