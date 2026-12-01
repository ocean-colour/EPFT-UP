"""Claude Fun model (cf_design.md, S2.2-S2.6). Owned by Stage 2.

Step 2: tokenisation and the lambda encoding. Step 3: set encoder, Bayesian
head and covariance construction (build_model). Step 4: labels and loss
(prepare_labels, gaussian_nll, elbo_loss). Step 5: predict, save_model,
load_model. Each band becomes one
token (r, u, Fourier(lambda)); a spectrum is a variable-length set of tokens,
padded per batch with a boolean mask. Nothing here depends on the number of
bands or their order.

Standardisation dict (consumed here, fitted by Stage 3 per fold; A4.2):
    s_R       float  global Rrs scale, sr-1 (training-fold median Rrs over all
                     bands and samples in the model range)
    sst_mean, sst_std            float, degC (training fold)
    y_mean, y_std                3-lists, log10(cells mL-1), order pro, syn, peuk
"""
import json
import os

import keras
import numpy as np
import xarray as xr
from keras import ops

from epft_up.claude_fun.contract import check_contract

DEFAULT_MODEL = {
    # S2.2: model wavelength range, nm, both ends inclusive. On the AMT24
    # 3.5 nm grid this keeps 400.5-698.0 nm (86 bands); 414-660 is the
    # MOANA-parity ablation.
    "wl_range_nm": (400.0, 700.0),
    # S2.2: lambda encoding sin/cos(2*pi*(lambda - 300 nm)/P_k) for 16
    # log-spaced periods P_k from 5 to 500 nm (32 features). Continuous in
    # lambda, so any grid is valid input.
    "lambda_ref_nm": 300.0,
    "fourier_period_min_nm": 5.0,
    "fourier_period_max_nm": 500.0,
    "fourier_n_periods": 16,
    # S2.3 set encoder (deterministic). Token MLP: features -> 64 -> 64 (GELU
    # between; step-3 choice); 2 pre-LayerNorm transformer blocks; final
    # LayerNorm (standard for pre-LN); attention pooling with one learned seed.
    "d_model": 64,
    "n_heads": 4,
    "ff_dim": 128,
    "n_blocks": 2,
    "dropout": 0.1,              # on the residual branches (step-3 choice)
    "mc_dropout": False,         # S2.3: dropout in the encoder at prediction
    # S2.3 Bayesian head: two variational dense layers (64, GELU) and a
    # variational output layer; local reparameterisation trick.
    "head_units": (64, 64),
    "prior_sigma": 1.0,          # S2.4 weight prior N(0, 1)
    "posterior_init_std": 0.01,  # step-3 choice: initial posterior std
    "sigma_min": 0.01,           # S2.3, standardised units
    "corr_mode": "shared",       # "shared" | "input" | "diag" (S2.3)
    # Step-3 choice: rho = rho_max * tanh(z), so R stays positive-definite in
    # float32 at any z (tanh(z) rounds to exactly 1 for |z| > ~9). With all
    # three |rho| at the cap, the smallest eigenvalue of R is 6.7e-5 at 0.99;
    # at 0.9999 R is no longer positive-definite after rounding to float32.
    "rho_max": 0.99,
    "seed": 0,
    # S2.2: Poisson counting noise sigma_count = (1/ln 10)/sqrt(n) in log10
    # (S2.2 writes 0.434), added to the diagonal of Sigma for observed taxa
    # with a known event count.
    "counting_noise": True,
    # S2.4: L = mean NLL + (beta / N) KL, N = independent labels in the fold.
    "beta": 1.0,
    # S2.4 optional linear KL warm-up, as a fraction of epochs. Step-4 choice:
    # off by default; Stage 3 decides.
    "kl_warmup_frac": 0.0,
}

TAXA = ("pro", "syn", "peuk")

# Per-token features: r = Rrs/s_R, u = sigma_Rrs/s_R, then the 32 Fourier
# features. Column 0 (r) is the one integrated gradients differentiates (S2.7).
SCALAR_FEATURES = ("r", "u")


def fourier_periods(cfg=DEFAULT_MODEL):
    """Inputs: cfg. Outputs: (K,) log-spaced periods, nm (5 ... 500)."""
    return np.geomspace(cfg["fourier_period_min_nm"], cfg["fourier_period_max_nm"],
                        cfg["fourier_n_periods"])


def fourier_features(wl, cfg=DEFAULT_MODEL):
    """Lambda encoding (S2.2).
    Inputs: wl, any shape, nm; cfg. Outputs: array of shape wl.shape + (2K,),
    the K sines (short to long period) followed by the K cosines."""
    phase = (2 * np.pi * (np.asarray(wl, float)[..., None] - cfg["lambda_ref_nm"])
             / fourier_periods(cfg))
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)


def token_feature_names(cfg=DEFAULT_MODEL):
    """Inputs: cfg. Outputs: list of the per-token feature names, in column order."""
    p = fourier_periods(cfg)
    return (list(SCALAR_FEATURES) + [f"sin_P{x:.1f}" for x in p]
            + [f"cos_P{x:.1f}" for x in p])


def n_token_features(cfg=DEFAULT_MODEL):
    """Inputs: cfg. Outputs: int, features per token (2 + 2K = 34 by default)."""
    return len(SCALAR_FEATURES) + 2 * cfg["fourier_n_periods"]


def spectrum_tokens(wl, rrs, sigma, s_R, cfg=DEFAULT_MODEL):
    """Tokens of one spectrum: bands inside the model range with finite Rrs
    and sigma. r and u use the single global scale s_R; there is no
    per-spectrum normalisation, because absolute magnitude carries biomass
    information (S2.2).
    Inputs: wl, rrs, sigma (w,) arrays (nm, sr-1, sr-1); s_R (sr-1); cfg.
    Outputs: (features (k, F), wl_kept (k,))."""
    wl, rrs, sigma = (np.asarray(a, float) for a in (wl, rrs, sigma))
    lo, hi = cfg["wl_range_nm"]
    keep = (wl >= lo) & (wl <= hi) & np.isfinite(rrs) & np.isfinite(sigma)
    feats = np.concatenate([(rrs[keep] / s_R)[:, None], (sigma[keep] / s_R)[:, None],
                            fourier_features(wl[keep], cfg)], axis=1)
    return feats, wl[keep]


def pad_tokens(feats_list, wl_list, pad_to=None):
    """Pad variable-length token sets into one batch.
    Inputs: feats_list (list of (k_i, F)); wl_list (list of (k_i,));
    pad_to (int or None = longest set). Outputs: tokens (n, T, F) float32,
    zeros at padding; mask (n, T) bool, True = real token; wavelength (n, T)
    float, NaN at padding."""
    n, F = len(feats_list), feats_list[0].shape[1]
    T = max(f.shape[0] for f in feats_list) if pad_to is None else int(pad_to)
    tokens = np.zeros((n, T, F), np.float32)
    mask = np.zeros((n, T), bool)
    wavelength = np.full((n, T), np.nan)
    for i, (f, w) in enumerate(zip(feats_list, wl_list)):
        if f.shape[0] > T:
            raise ValueError(f"sample {i} has {f.shape[0]} tokens > pad_to={T}")
        tokens[i, :f.shape[0]], mask[i, :f.shape[0]] = f, True
        wavelength[i, :w.size] = w
    return tokens, mask, wavelength


def prepare_inputs(ds, standardisation, cfg=DEFAULT_MODEL, pad_to=None):
    """Model inputs from an A4.1 dataset.
    Inputs: ds (A4.1 Dataset); standardisation (dict, see module docstring);
    cfg; pad_to (int or None). Outputs: dict with 'tokens' (n, T, F) float32,
    'mask' (n, T) bool, 'wavelength' (n, T) nm (NaN at padding) and 'sst'
    (n, 1) float32, z-scored with the training-fold SST statistics.
    Raises ValueError if any sample has no usable band in the model range or
    a non-finite SST."""
    check_contract(ds)
    bad_sst = np.flatnonzero(~np.isfinite(ds["sst"].values))
    if bad_sst.size:
        raise ValueError(f"samples with non-finite SST: {bad_sst.tolist()}")
    wl, s_R = ds["wavelength"].values, standardisation["s_R"]
    rrs, sig = ds["rrs"].values, ds["sigma_rrs"].values
    pairs = [spectrum_tokens(wl, rrs[i], sig[i], s_R, cfg) for i in range(len(rrs))]
    empty = [i for i, (f, _) in enumerate(pairs) if f.shape[0] == 0]
    if empty:
        raise ValueError(f"samples with no usable band in {cfg['wl_range_nm']} nm: {empty}")
    tokens, mask, wavelength = pad_tokens([f for f, _ in pairs], [w for _, w in pairs], pad_to)
    sst = (ds["sst"].values - standardisation["sst_mean"]) / standardisation["sst_std"]
    return {"tokens": tokens, "mask": mask, "wavelength": wavelength,
            "sst": sst.astype(np.float32)[:, None]}



# --- Step 3: layers ---------------------------------------------------------
# Custom Keras layers are the one permitted exception to "methods, not
# classes" (A5, S2.6).

def _softplus_inv(y):
    """Inputs: y > 0. Outputs: x with softplus(x) = y."""
    return float(np.log(np.expm1(y)))


def gaussian_kl(mu, sigma, prior_sigma):
    """KL( N(mu, sigma^2) || N(0, prior_sigma^2) ), summed over all entries.
    Inputs: tensors mu, sigma; float prior_sigma. Outputs: scalar tensor."""
    s2, p2 = ops.square(sigma), prior_sigma ** 2
    return ops.sum(ops.log(prior_sigma / sigma) + (s2 + ops.square(mu)) / (2 * p2) - 0.5)


class KeyMask(keras.layers.Layer):
    """Boolean token mask (B, T) -> attention mask over keys (B, 1, T)."""

    def call(self, mask):
        return ops.expand_dims(ops.cast(mask, "bool"), 1)


class TransformerBlock(keras.layers.Layer):
    """Pre-LayerNorm encoder block (S2.3): x + Drop(MHA(LN x)), then
    x + Drop(FFN(LN x)). Masked attention: padded tokens are never keys."""

    def __init__(self, d_model, n_heads, ff_dim, dropout, **kw):
        super().__init__(**kw)
        self.ln1, self.ln2 = keras.layers.LayerNormalization(), keras.layers.LayerNormalization()
        self.mha = keras.layers.MultiHeadAttention(n_heads, d_model // n_heads)
        self.ff1 = keras.layers.Dense(ff_dim, activation="gelu")
        self.ff2 = keras.layers.Dense(d_model)
        self.drop1, self.drop2 = keras.layers.Dropout(dropout), keras.layers.Dropout(dropout)

    def call(self, x, attn_mask, training=None):
        y = self.ln1(x)
        x = x + self.drop1(self.mha(y, y, attention_mask=attn_mask), training=training)
        y = self.ff2(self.ff1(self.ln2(x)))
        return x + self.drop2(y, training=training)


class SeedPooling(keras.layers.Layer):
    """Attention pooling (S2.3): one learned seed query attends over the
    tokens. Outputs (B, d_model); the attention weights are kept for the
    diagnostic of S2.7 (not attribution)."""

    def __init__(self, d_model, n_heads, **kw):
        super().__init__(**kw)
        self.d_model = d_model
        self.mha = keras.layers.MultiHeadAttention(n_heads, d_model // n_heads)

    def build(self, input_shape):
        self.seed_query = self.add_weight(shape=(1, 1, self.d_model), name="seed_query",
                                          initializer="glorot_uniform")

    def call(self, x, attn_mask, return_scores=False):
        q = ops.broadcast_to(self.seed_query, (ops.shape(x)[0], 1, self.d_model))
        out, scores = self.mha(q, x, attention_mask=attn_mask, return_attention_scores=True)
        return (out[:, 0], scores) if return_scores else out[:, 0]


class VariationalDense(keras.layers.Layer):
    """Dense layer with a mean-field Gaussian posterior over weights and
    biases (S2.3), sampled with the local reparameterisation trick: the
    pre-activation is drawn from N(x W_mu + b_mu, x^2 sigma_W^2 + sigma_b^2),
    a fresh draw per example and call. sample_flag = 0 uses the posterior
    means (deterministic; for tests and diagnostics)."""

    def __init__(self, units, activation=None, prior_sigma=1.0, init_std=0.01,
                 bias_init=None, seed=0, **kw):
        super().__init__(**kw)
        self.units, self.activation = units, keras.activations.get(activation)
        self.prior_sigma, self.init_std = prior_sigma, init_std
        self.bias_init = np.zeros(units) if bias_init is None else np.asarray(bias_init, float)
        self.noise_seed = keras.random.SeedGenerator(seed)

    def build(self, input_shape):
        n_in, rho0 = input_shape[-1], keras.initializers.Constant(_softplus_inv(self.init_std))
        self.kernel_mu = self.add_weight(shape=(n_in, self.units), name="kernel_mu",
                                         initializer="glorot_uniform")
        self.kernel_rho = self.add_weight(shape=(n_in, self.units), name="kernel_rho",
                                          initializer=rho0)
        self.bias_mu = self.add_weight(shape=(self.units,), name="bias_mu",
                                       initializer=keras.initializers.Constant(self.bias_init))
        self.bias_rho = self.add_weight(shape=(self.units,), name="bias_rho", initializer=rho0)
        self.sample_flag = self.add_weight(shape=(), name="sample_flag", initializer="ones",
                                           trainable=False)

    def call(self, x):
        m = ops.matmul(x, self.kernel_mu) + self.bias_mu
        v = (ops.matmul(ops.square(x), ops.square(ops.softplus(self.kernel_rho)))
             + ops.square(ops.softplus(self.bias_rho)))
        eps = keras.random.normal(ops.shape(m), seed=self.noise_seed)
        return self.activation(m + self.sample_flag * ops.sqrt(v) * eps)

    def kl(self):
        """Outputs: scalar KL(q || p) of this layer's weights and biases."""
        return (gaussian_kl(self.kernel_mu, ops.softplus(self.kernel_rho), self.prior_sigma)
                + gaussian_kl(self.bias_mu, ops.softplus(self.bias_rho), self.prior_sigma))


class VariationalBias(keras.layers.Layer):
    """Input-independent variational parameters (the shared-mode z of S2.3):
    k values with a mean-field Gaussian posterior and the same N(0, 1)
    weight prior; one draw per example. Called on any (B, ...) tensor only
    to get the batch size."""

    def __init__(self, k, prior_sigma=1.0, init_std=0.01, seed=0, **kw):
        super().__init__(**kw)
        self.k, self.prior_sigma, self.init_std = k, prior_sigma, init_std
        self.noise_seed = keras.random.SeedGenerator(seed)

    def build(self, input_shape):
        rho0 = keras.initializers.Constant(_softplus_inv(self.init_std))
        self.mu = self.add_weight(shape=(self.k,), name="mu", initializer="zeros")
        self.rho = self.add_weight(shape=(self.k,), name="rho", initializer=rho0)
        self.sample_flag = self.add_weight(shape=(), name="sample_flag", initializer="ones",
                                           trainable=False)

    def call(self, x):
        eps = keras.random.normal((ops.shape(x)[0], self.k), seed=self.noise_seed)
        return self.mu + self.sample_flag * ops.softplus(self.rho) * eps

    def kl(self):
        """Outputs: scalar KL(q || p) of the k parameters."""
        return gaussian_kl(self.mu, ops.softplus(self.rho), self.prior_sigma)


def corr_cholesky_from_z(z, rho_max):
    """Cholesky factor L of the 3x3 correlation matrix R = L L^T from the
    canonical partial correlations rho12 = c tanh z1, rho13 = c tanh z2,
    rho23|1 = c tanh z3 (S2.3; c = rho_max). Valid (positive-definite) for
    any z. Inputs: z (B, 3). Outputs: (B, 3, 3) lower-triangular."""
    r = rho_max * ops.tanh(z)
    r12, r13, r231 = r[:, 0], r[:, 1], r[:, 2]
    zero, one = ops.zeros_like(r12), ops.ones_like(r12)
    c12, c13 = ops.sqrt(1 - ops.square(r12)), ops.sqrt(1 - ops.square(r13))
    c231 = ops.sqrt(1 - ops.square(r231))
    rows = [ops.stack([one, zero, zero], axis=-1),
            ops.stack([r12, c12, zero], axis=-1),
            ops.stack([r13, r231 * c13, c13 * c231], axis=-1)]
    return ops.stack(rows, axis=1)


class GaussianOutput(keras.layers.Layer):
    """Raw head outputs -> mu (B, 3), sigma (B, 3) = softplus(s) + sigma_min,
    and corr_chol (B, 3, 3), the Cholesky factor of R (S2.3). z comes from
    the shared VariationalBias ("shared"), from raw[:, 6:9] ("input"), or
    R = I ("diag")."""

    def __init__(self, corr_mode, sigma_min, rho_max, **kw):
        super().__init__(**kw)
        self.corr_mode, self.sigma_min, self.rho_max = corr_mode, sigma_min, rho_max

    def call(self, raw, z=None):
        mu, sigma = raw[:, :3], ops.softplus(raw[:, 3:6]) + self.sigma_min
        if self.corr_mode == "input":
            z = raw[:, 6:9]
        if self.corr_mode == "diag":
            chol = ops.broadcast_to(ops.eye(3), (ops.shape(raw)[0], 3, 3))
        else:
            chol = corr_cholesky_from_z(z, self.rho_max)
        return {"mu": mu, "sigma": sigma, "corr_chol": chol}


# --- Step 3: model assembly --------------------------------------------------

def _encoder(tokens, mask, cfg):
    """Token MLP -> transformer blocks -> final LN -> seed pooling.
    Inputs: symbolic tokens (B, T, F), mask (B, T); cfg. Outputs: h (B, d)."""
    d = cfg["d_model"]
    x = keras.layers.Dense(d, activation="gelu", name="token_mlp_1")(tokens)
    x = keras.layers.Dense(d, name="token_mlp_2")(x)
    attn = KeyMask(name="key_mask")(mask)
    for b in range(cfg["n_blocks"]):
        x = TransformerBlock(d, cfg["n_heads"], cfg["ff_dim"], cfg["dropout"],
                             name=f"block_{b}")(x, attn, training=True if cfg["mc_dropout"] else None)
    x = keras.layers.LayerNormalization(name="final_ln")(x)
    return SeedPooling(d, cfg["n_heads"], name="pool")(x, attn)


def _head(h, sst, cfg):
    """[h, SST] -> variational dense layers -> GaussianOutput.
    Inputs: symbolic h (B, d), sst (B, 1); cfg. Outputs: dict of tensors."""
    kw = {"prior_sigma": cfg["prior_sigma"], "init_std": cfg["posterior_init_std"]}
    x = keras.layers.Concatenate(name="h_sst")([h, sst])
    for i, u in enumerate(cfg["head_units"]):
        x = VariationalDense(u, "gelu", seed=cfg["seed"] + 1 + i, name=f"head_{i}", **kw)(x)
    n_raw = 9 if cfg["corr_mode"] == "input" else 6
    # Initial output: mu = 0 and sigma = 1 in standardised units.
    b0 = np.zeros(n_raw)
    b0[3:6] = _softplus_inv(1.0 - cfg["sigma_min"])
    raw = VariationalDense(n_raw, None, bias_init=b0, seed=cfg["seed"] + 10,
                           name="head_out", **kw)(x)
    out_layer = GaussianOutput(cfg["corr_mode"], cfg["sigma_min"], cfg["rho_max"], name="gauss")
    if cfg["corr_mode"] == "shared":
        z = VariationalBias(3, seed=cfg["seed"] + 11, name="corr_z", **kw)(raw)
        return out_layer(raw, z)
    return out_layer(raw)


def build_model(config=DEFAULT_MODEL):
    """Build the Claude Fun model (S2.3). Weights are initialised from
    config['seed'], so the same config gives the same model.
    Inputs: config (DEFAULT_MODEL-like dict). Outputs: keras.Model taking
    {'tokens', 'mask', 'sst'} (as from prepare_inputs) and returning
    {'mu', 'sigma', 'corr_chol'}, all in standardised label units."""
    cfg = dict(config)
    if cfg["corr_mode"] not in ("shared", "input", "diag"):
        raise ValueError(f"corr_mode {cfg['corr_mode']!r}")
    keras.utils.set_random_seed(cfg["seed"])
    inputs = {"tokens": keras.Input((None, n_token_features(cfg)), name="tokens"),
              "mask": keras.Input((None,), dtype="bool", name="mask"),
              "sst": keras.Input((1,), name="sst")}
    h = _encoder(inputs["tokens"], inputs["mask"], cfg)
    out = _head(h, inputs["sst"], cfg)
    model = keras.Model(inputs, out, name="claude_fun")
    model.cf_config = cfg          # read by predict, save_model
    return model


def variational_layers(model):
    """Inputs: model. Outputs: list of its VariationalDense/VariationalBias layers."""
    return [l for l in model.layers if isinstance(l, (VariationalDense, VariationalBias))]


def set_weight_sampling(model, on):
    """Switch weight sampling on (posterior draws) or off (posterior means).
    Inputs: model; bool. Outputs: None."""
    for layer in variational_layers(model):
        layer.sample_flag.assign(1.0 if on else 0.0)


def model_kl(model):
    """Inputs: model. Outputs: scalar tensor, total KL over the head (S2.4)."""
    return sum(layer.kl() for layer in variational_layers(model))


def covariance(sigma, corr_chol):
    """Sigma = D R D with D = diag(sigma), R = L L^T (S2.3).
    Inputs: sigma (B, 3), corr_chol (B, 3, 3). Outputs: (B, 3, 3)."""
    chol = ops.expand_dims(sigma, -1) * corr_chol          # D L, Cholesky of Sigma
    return ops.matmul(chol, ops.transpose(chol, (0, 2, 1)))


def model_inputs(x):
    """Inputs: prepare_inputs dict. Outputs: the subset the model consumes."""
    return {k: x[k] for k in ("tokens", "mask", "sst")}



# --- Step 4: labels and loss (S2.2, S2.4) -------------------------------------

LOG10_E = 1.0 / np.log(10.0)   # 0.434: d log10(n) per unit relative change


def prepare_labels(ds, standardisation, cfg=DEFAULT_MODEL):
    """Standardised labels and masks for the loss.
    Censored entries contribute P(y < log10 DL | observed taxa); missing
    entries are marginalised out (S2.4). Samples with two or more censored
    taxa, or with no observed or censored taxon, are excluded (valid = 0)
    and counted.
    Inputs: ds (A4.1); standardisation (y_mean, y_std); cfg.
    Outputs: dict of float32 arrays y, obs, cen, thr, count_var (n, 3) and
    valid (n,), all in standardised label units (count_var in their
    square), plus ints n_multi_censored, n_no_label."""
    check_contract(ds)
    mean = np.asarray(standardisation["y_mean"], float)
    std = np.asarray(standardisation["y_std"], float)
    ab, cen = ds["abundance"].values, ds["censored"].values.copy()
    obs = np.isfinite(ab) & ~cen                       # A4.1: > 0 where observed
    dl, n_ev = ds["dl"].values, ds["n_events"].values
    if np.any(cen & ~(dl > 0)):
        raise ValueError("censored entries without a positive detection limit")
    y = np.where(obs, (np.log10(np.where(obs, ab, 1.0)) - mean) / std, 0.0)
    thr = np.where(cen, (np.log10(np.where(cen, dl, 1.0)) - mean) / std, 0.0)
    has_n = obs & np.isfinite(n_ev) & (n_ev > 0) & bool(cfg["counting_noise"])
    count_var = np.where(has_n, (LOG10_E / np.sqrt(np.where(has_n, n_ev, 1.0)) / std) ** 2, 0.0)
    multi = cen.sum(axis=1) >= 2
    no_label = (obs.sum(axis=1) == 0) & (cen.sum(axis=1) == 0)
    valid = ~multi & ~no_label
    obs, cen = obs & valid[:, None], cen & valid[:, None]   # excluded samples: NLL = 0
    f = lambda a: np.asarray(a, np.float32)  # noqa: E731
    return {"y": f(y), "obs": f(obs), "cen": f(cen), "thr": f(thr), "count_var": f(count_var),
            "valid": f(valid), "n_multi_censored": int(multi.sum()),
            "n_no_label": int(no_label.sum())}


def log_ndtr(x):
    """log Phi(x), stable for very negative x: direct erfc form above -10,
    asymptotic series log phi(x) - log(-x) + log(1 - x^-2 + 3x^-4 - 15x^-6)
    below (relative error < 1e-6 there). Inputs: tensor. Outputs: tensor."""
    x = ops.convert_to_tensor(x)
    hi = ops.maximum(x, -10.0)
    direct = ops.log(0.5 * ops.erfc(-hi / np.sqrt(2.0)))
    lo = ops.minimum(x, -10.0)
    r = 1.0 / ops.square(lo)
    asym = (-0.5 * ops.square(lo) - ops.log(-lo) - 0.5 * np.log(2 * np.pi)
            + ops.log(1.0 - r + 3.0 * r * r - 15.0 * r * r * r))
    return ops.where(x > -10.0, direct, asym)


def scaled_correlation(sigma, corr_chol, count_var):
    """Sigma_eff in sigma-scaled coordinates: R + diag(count_var / sigma^2), so
    Sigma_eff = D R_eff D (S2.2). Working with R_eff keeps the matrix well
    conditioned whatever the sigma_k. Inputs: (B, 3), (B, 3, 3), (B, 3).
    Outputs: (B, 3, 3)."""
    R = ops.matmul(corr_chol, ops.transpose(corr_chol, (0, 2, 1)))
    return R + ops.expand_dims(count_var / ops.square(sigma), -1) * ops.eye(3)


def gaussian_nll(out, lab):
    """Per-sample joint NLL (S2.4), standardised log space:
    -log N(y_O; mu_O, Sigma_OO) - log P(y_C < t_C | y_O), with Sigma_eff
    including counting noise, missing taxa marginalised, at most one
    censored taxon. Unobserved dimensions are replaced by independent unit
    variables with zero residual, which leaves the observed block's
    likelihood unchanged; their constant is not added.
    Inputs: out (model dict); lab (prepare_labels dict, tensors or arrays).
    Outputs: (B,) NLL, 0 for excluded samples."""
    mu, sigma = out["mu"], out["sigma"]
    obs, cen = (ops.convert_to_tensor(lab[k]) for k in ("obs", "cen"))
    w = obs * (ops.convert_to_tensor(lab["y"]) - mu) / sigma
    Rt = scaled_correlation(sigma, out["corr_chol"], ops.convert_to_tensor(lab["count_var"]))
    A = (Rt * ops.expand_dims(obs, 2) * ops.expand_dims(obs, 1)
         + ops.eye(3) * ops.expand_dims(1.0 - obs, 1))
    LA = ops.cholesky(A)
    u = ops.solve_triangular(LA, ops.expand_dims(w, -1), lower=True)[..., 0]
    logdet = 2.0 * ops.sum(ops.log(ops.diagonal(LA, axis1=1, axis2=2)), axis=1)
    nll_obs = (0.5 * (ops.sum(ops.square(u), axis=1) + logdet
                      + ops.sum(obs, axis=1) * np.log(2 * np.pi))
               + ops.sum(obs * ops.log(sigma), axis=1))
    return nll_obs + _censored_term(mu, sigma, Rt, LA, u, obs, cen,
                                    ops.convert_to_tensor(lab["thr"]))


def _censored_term(mu, sigma, Rt, LA, u, obs, cen, thr):
    """-log P(y_c < t_c | y_O) for the (at most one) censored taxon c, in
    sigma-scaled coordinates: conditional mean r_cO^T R_OO^-1 w_O, variance
    R_cc - r_cO^T R_OO^-1 r_Oc. Inputs: tensors from gaussian_nll.
    Outputs: (B,), 0 where nothing is censored."""
    has_c = ops.sum(cen, axis=1)
    r_c = ops.einsum("bi,bij->bj", cen, Rt) * obs                 # cross terms to O
    q = ops.solve_triangular(LA, ops.expand_dims(r_c, -1), lower=True)[..., 0]
    m = ops.sum(q * u, axis=1)
    r_cc = ops.sum(cen * ops.diagonal(Rt, axis1=1, axis2=2), axis=1)
    s2 = ops.where(has_c > 0, r_cc - ops.sum(ops.square(q), axis=1), 1.0)
    t = ops.sum(cen * (thr - mu) / sigma, axis=1)
    return -has_c * log_ndtr((t - m) / ops.sqrt(ops.maximum(s2, 1e-12)))


def elbo_loss(out, lab, kl, n_labels, beta=1.0):
    """Negative ELBO (S2.4): mean NLL over the batch's valid samples plus
    (beta / N) KL, with N the number of independent labels in the training
    fold, never the number of (augmented) spectra.
    Inputs: out; lab; kl (scalar, model_kl); n_labels (int N); beta.
    Outputs: dict of scalar tensors 'loss', 'nll', 'kl_term'."""
    valid = ops.convert_to_tensor(lab["valid"])
    nll = ops.sum(gaussian_nll(out, lab) * valid) / ops.maximum(ops.sum(valid), 1.0)
    kl_term = beta * kl / float(n_labels)
    return {"loss": nll + kl_term, "nll": nll, "kl_term": kl_term}


def kl_weight(epoch, n_epochs, cfg=DEFAULT_MODEL):
    """beta for this epoch: linear warm-up over the first kl_warmup_frac of
    epochs (S2.4, optional), then cfg['beta']. Inputs: epoch (0-based),
    n_epochs, cfg. Outputs: float."""
    n_warm = cfg["kl_warmup_frac"] * n_epochs
    if n_warm <= 0:
        return float(cfg["beta"])
    return float(cfg["beta"]) * min(1.0, (epoch + 1) / n_warm)



# --- Step 5: prediction, save and load (S2.5) --------------------------------

def _head_forward(model, h, sst):
    """Run the Bayesian head on pooled vectors (one weight draw per row).
    Inputs: model; h (B, d); sst (B, 1). Outputs: model output dict."""
    x = model.get_layer("h_sst")([h, sst])
    n_hidden = len(model.cf_config["head_units"])
    for i in range(n_hidden):
        x = model.get_layer(f"head_{i}")(x)
    raw = model.get_layer("head_out")(x)
    if model.cf_config["corr_mode"] == "shared":
        return model.get_layer("gauss")(raw, model.get_layer("corr_z")(raw))
    return model.get_layer("gauss")(raw)


def _draws(model, x, T):
    """T posterior draws of (mu, Sigma) for a chunk, standardised units.
    The deterministic encoder runs once and the head T times on tiled h,
    unless MC dropout is on (then the whole model runs T times).
    Inputs: model; x (model_inputs dict, B samples); T.
    Outputs: mu (T, B, 3), cov (T, B, 3, 3) numpy float64."""
    B = x["sst"].shape[0]
    if model.cf_config["mc_dropout"]:
        outs = [model(x, training=False) for _ in range(T)]
        mu = np.stack([np.asarray(o["mu"]) for o in outs])
        cov = np.stack([np.asarray(covariance(o["sigma"], o["corr_chol"])) for o in outs])
        return mu.astype(float), cov.astype(float)
    encoder = keras.Model(model.input, model.get_layer("pool").output)
    h = encoder(x, training=False)
    o = _head_forward(model, ops.tile(h, (T, 1)), ops.tile(ops.convert_to_tensor(x["sst"]), (T, 1)))
    mu = np.asarray(o["mu"], float).reshape(T, B, 3)
    cov = np.asarray(covariance(o["sigma"], o["corr_chol"]), float).reshape(T, B, 3, 3)
    return mu, cov


def predictive_moments(mu_t, cov_t):
    """Law of total covariance over weight draws (S2.5).
    Inputs: mu_t (T, B, 3); cov_t (T, B, 3, 3). Outputs: mean (B, 3),
    aleatoric = mean_t Sigma_t, epistemic = cov_t(mu_t) (1/T normalisation),
    total = their sum; all (B, 3, 3) except mean."""
    mean = mu_t.mean(axis=0)
    d = mu_t - mean
    epi = np.einsum("tbi,tbj->bij", d, d) / mu_t.shape[0]
    ale = cov_t.mean(axis=0)
    return mean, ale, epi, ale + epi


def _prediction_dataset(ds, mean, ale, epi, tot, T):
    """Assemble the A4.2 prediction Dataset (log10 cells mL-1)."""
    sd = np.sqrt(np.diagonal(tot, axis1=1, axis2=2))
    corr = tot / (sd[:, :, None] * sd[:, None, :])
    st, stt = ("sample", "taxon"), ("sample", "taxon", "taxon2")
    u = {"units": "log10(cells mL-1)"}
    out = xr.Dataset(
        {"mean": (st, mean, u), "sigma": (st, sd, u),
         "cov_aleatoric": (stt, ale, {"units": "log10(cells mL-1)^2"}),
         "cov_epistemic": (stt, epi, {"units": "log10(cells mL-1)^2"}),
         "cov_total": (stt, tot, {"units": "log10(cells mL-1)^2"}),
         "corr": (stt, corr, {"units": "1"})},
        coords={"taxon": list(TAXA), "taxon2": list(TAXA),
                "station": ("sample", ds["station"].values)})
    out.attrs["n_weight_samples"] = int(T)
    return out


def predict(model, ds, standardisation, T=200, chunk=256):
    """Posterior predictive for an A4.1 dataset (S2.5, A4.2).
    T weight draws per sample (MC dropout too if config mc_dropout); dropout
    otherwise off. Moments are returned in log10(cells mL-1): mean, aleatoric,
    epistemic and total covariance, per-taxon sigma = sqrt(total diagonal)
    (the MOANA-comparable product) and the correlation of the total.
    Counting noise is not included: Sigma is retrieval uncertainty (S2.2).
    Inputs: model (build_model/load_model); ds (A4.1); standardisation dict;
    T; chunk (samples per pass). Outputs: xarray.Dataset."""
    set_weight_sampling(model, True)
    x = model_inputs(prepare_inputs(ds, standardisation, model.cf_config))
    m = np.asarray(standardisation["y_mean"], float)
    s = np.asarray(standardisation["y_std"], float)
    parts = []
    for a in range(0, x["sst"].shape[0], chunk):
        xc = {k: v[a:a + chunk] for k, v in x.items()}
        mu_t, cov_t = _draws(model, xc, T)
        parts.append(predictive_moments(m + s * mu_t, cov_t * np.outer(s, s)))
    mean, ale, epi, tot = (np.concatenate(p) for p in zip(*parts))
    return _prediction_dataset(ds, mean, ale, epi, tot, T)


def save_model(model, run_dir):
    """Write model.weights.h5 and model_config.json (the config it was built
    with) to run_dir. Inputs: model; run_dir. Outputs: None."""
    os.makedirs(run_dir, exist_ok=True)
    model.save_weights(os.path.join(run_dir, "model.weights.h5"))
    with open(os.path.join(run_dir, "model_config.json"), "w") as fh:
        json.dump(model.cf_config, fh, indent=1)


def load_model(run_dir):
    """Rebuild a model from run_dir/model_config.json and load its weights.
    Inputs: run_dir. Outputs: keras.Model (weight sampling as saved)."""
    with open(os.path.join(run_dir, "model_config.json")) as fh:
        cfg = json.load(fh)
    model = build_model(cfg)
    model.load_weights(os.path.join(run_dir, "model.weights.h5"))
    return model


def shared_correlation(model):
    """Learned correlation matrix of a corr_mode='shared' model at the
    posterior mean of z. Inputs: model. Outputs: (3, 3) numpy array."""
    if model.cf_config["corr_mode"] != "shared":
        raise ValueError("shared_correlation needs corr_mode='shared'")
    z = ops.expand_dims(model.get_layer("corr_z").mu, 0)
    L = np.asarray(corr_cholesky_from_z(z, model.cf_config["rho_max"]), float)[0]
    return L @ L.T
