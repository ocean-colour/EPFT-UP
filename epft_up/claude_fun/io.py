"""Stage 1 readers (cf_design.md, A5 and S1.2).

Contents so far: the BODC AFC flow-cytometry reader and the detection-limit
fit (checkpoint 1); the HyperSAS .sav reader (Step P0, checkpoint 2); the
Jordan underway SST reader (S1.4, checkpoint 6); the Brewin et al. 2023
optics reader for the transfer set (S1.5, checkpoint 8).

Configuration is passed in explicitly (``cfg`` = ``pipeline.DEFAULT_PIPELINE``
or a modified copy); this module never imports pipeline.py.
"""
import csv
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy.io import readsav


# --------------------------------------------------------------------------
# AFC reader
# --------------------------------------------------------------------------

def _read_rows(path):
    """Inputs: path to a BODC AFC CSV. Outputs: (header list, list of rows).

    The csv module is used instead of pandas because every parameter column is
    followed by a flag column with the *same* name ('QV:BODC'); pandas would
    rename them and hide the pairing.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def _find_meta_column(header, prefixes, name):
    """Find the one header that starts with any of ``prefixes`` (case-blind).

    Inputs: header (list of str), prefixes (list of str), name (for errors).
    Outputs: column index. Raises ValueError if none or several match, and
    lists the header so the config can be fixed rather than guessed.
    """
    low = [h.lower() for h in header]
    hits = [i for i, h in enumerate(low)
            if any(h.startswith(p.lower()) for p in prefixes)]
    if len(hits) != 1:
        raise ValueError(f"AFC column '{name}': {len(hits)} matches for "
                         f"{prefixes}; header is {header}")
    return hits[0]


def _find_taxon_columns(header, codes):
    """Map each taxon to its (value, QV flag) column indices by BODC code.

    Inputs: header, codes (dict BODC code -> taxon). Outputs: dict taxon ->
    (value_index, flag_index). The flag column is the one immediately to the
    right of its parameter (S1.2, Step P5: paired by position).
    """
    out = {}
    for code, taxon in codes.items():
        hits = [i for i, h in enumerate(header) if h.startswith(code)]
        if len(hits) != 1:
            raise ValueError(f"BODC code {code}: {len(hits)} columns; header {header}")
        i = hits[0]
        if i + 1 >= len(header) or not header[i + 1].upper().startswith("QV"):
            raise ValueError(f"{code} is not followed by a QV flag column")
        out[taxon] = (i, i + 1)
    return out


def _parse_abundance(value, flag, missing_flags):
    """Inputs: raw value string, raw QV flag string, flags meaning missing.
    Outputs: float abundance (cells mL-1) or NaN.

    Zero is kept as 0.0 (= below detection, censored later); 'N' and blank
    values are missing (S1.2, Step P5, rule 1).
    """
    v, f = value.strip(), flag.strip()
    if f in missing_flags or v in ("", "N"):
        return np.nan
    return float(v)


def _meta_record(row, idx, time_format):
    """Inputs: one CSV row, dict of metadata column indices, time format.
    Outputs: dict of the sample's metadata fields."""
    return {
        "cruise": row[idx["cruise"]].strip(),
        "station": row[idx["station"]].strip(),
        "time_cast": pd.to_datetime(row[idx["time"]].strip(), format=time_format),
        "lat": float(row[idx["lat"]]),
        "lon": float(row[idx["lon"]]),
        "depth": float(row[idx["depth"]]),
        "bottle_flag": int(float(row[idx["bottle_flag"]] or 0)),
    }


def read_afc(path, cfg):
    """Read a BODC AFC flow-cytometry CSV into a tidy table.

    Inputs: path (str); cfg (dict) with keys 'afc_meta_prefixes',
    'bodc_taxon_codes', 'afc_time_format', 'afc_missing_flags'.
    Outputs: pandas.DataFrame, one row per bottle sample, columns cruise,
    station, time_cast (UTC, cast start), lat, lon, depth, bottle_flag, and for
    each taxon ``<taxon>`` (cells mL-1, NaN = missing, 0 = below detection) and
    ``<taxon>_qv`` (raw BODC flag). Columns are found by header, never by
    position, because their order differs between cruises.
    """
    header, rows = _read_rows(path)
    idx = {name: _find_meta_column(header, pre, name)
           for name, pre in cfg["afc_meta_prefixes"].items()}
    tax = _find_taxon_columns(header, cfg["bodc_taxon_codes"])
    records = []
    for r in rows:
        rec = _meta_record(r, idx, cfg["afc_time_format"])
        for taxon, (iv, iq) in tax.items():
            rec[taxon] = _parse_abundance(r[iv], r[iq], cfg["afc_missing_flags"])
            rec[taxon + "_qv"] = r[iq].strip()
        records.append(rec)
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------
# Detection limit = one event = quantisation step of the abundances
# --------------------------------------------------------------------------

def _counts_per_value(step, vmax, rel_jitter=0.0, n_jitter=1):
    """Expected number of event numbers k >= 1 that round to each value.

    The analysed volume varies a little between samples (AMT23's fractional
    values show one-event steps of 1.31-1.40, i.e. +-3.4 %), so the step is
    averaged over a uniform +-rel_jitter range. Without this, values such as
    6 or 9, which a fixed 1.37 step cannot produce but jittered steps do,
    would wrongly count against the true step.
    Inputs: step (cells mL-1 per event), vmax, rel_jitter, n_jitter.
    Outputs: float array, length vmax-1, entry j for value j+1.
    """
    out = np.zeros(vmax - 1)
    for s in step * (1 + np.linspace(-rel_jitter, rel_jitter, n_jitter)):
        k = np.arange(1, int(np.ceil(vmax / s)) + 2)
        v = np.floor(k * s + 0.5).astype(int)      # round half up, like printf
        v = v[(v >= 1) & (v < vmax)]
        out += np.bincount(v, minlength=vmax)[1:vmax]
    return out / n_jitter


def _log_density_shapes(f):
    """Smooth abundance densities exp(b1*x + b2*x^2), x = v/vmax, on a grid.
    Inputs: cfg['dl_fit']. Outputs: array (n_shapes, vmax-1)."""
    x = np.arange(1, f["vmax"]) / f["vmax"]
    b = np.linspace(-f["shape_range"], f["shape_range"], f["n_shape"])
    b1, b2 = np.meshgrid(b, b, indexing="ij")
    return np.exp(b1.ravel()[:, None] * x + b2.ravel()[:, None] * x ** 2)


def _log_prob_table(steps, f):
    """Log-probability of each value for each (step, density shape).

    Model: the abundance density below vmax is smooth (log-quadratic, later
    profiled out); the file reports round(k*step) for integer event numbers k,
    so value v gets weight (#k rounding to v) * density(v); a fraction eps are
    strays. Under step = 1 every integer is reachable once, the "no
    quantisation" reference. Inputs: steps (array), f = cfg['dl_fit'].
    Outputs: array (n_steps, n_shapes, vmax-1).
    """
    c = np.array([_counts_per_value(s, f["vmax"], f["rel_jitter"], f["n_jitter"])
                  for s in steps])
    w = c[:, None, :] * _log_density_shapes(f)[None]
    p = (1 - f["eps"]) * w / w.sum(-1, keepdims=True) + f["eps"] / (f["vmax"] - 1)
    return np.log(p)


def rounding_loglik(obs, logp):
    """Inputs: obs (counts of values 1..vmax-1), logp from _log_prob_table.
    Outputs: log-likelihood per step, maximised over density shape."""
    return (logp @ obs).max(axis=1)


def _null_gain(obs, logp_grid, logp_1, f, rng):
    """Best log-likelihood gain over step = 1 for unquantised data that share
    the observed smooth density and sample size (look-elsewhere calibration).
    Inputs: obs histogram, log-prob tables for the grid and for step 1, f,
    rng. Outputs: float gain."""
    shapes = _log_density_shapes(f)
    p = shapes / shapes.sum(-1, keepdims=True)
    best = p[np.argmax(np.log(p) @ obs)]
    sim = rng.multinomial(int(obs.sum()), best).astype(float)
    return float(rounding_loglik(sim, logp_grid).max() - rounding_loglik(sim, logp_1)[0])


def _fit_integer(v, cfg):
    """Grid fit of the step for rounded (integer) files, with a null test.
    Inputs: positive integer values < vmax, cfg['dl_fit']. Outputs: dict."""
    f = cfg["dl_fit"]
    obs = np.bincount(v.astype(int), minlength=f["vmax"])[1:f["vmax"]].astype(float)
    grid = np.arange(f["step_min"], f["step_max"], f["step_res"])
    logp_grid, logp_1 = _log_prob_table(grid, f), _log_prob_table([1.0], f)
    ll = rounding_loglik(obs, logp_grid)
    gain = float(ll.max() - rounding_loglik(obs, logp_1)[0])
    rng = np.random.default_rng(f["null_seed"])
    null = np.array([_null_gain(obs, logp_grid, logp_1, f, rng)
                     for _ in range(f["n_null"])])
    p_value = float((1 + np.sum(null >= gain)) / (1 + null.size))
    near = grid[ll >= ll.max() - f["near_equal_dloglik"]]
    return {"method": "rounding", "step": float(np.median(grid[ll == ll.max()])),
            "step_range": (float(near.min()), float(near.max())),
            "dloglik_vs_1": gain, "null_p": p_value, "n_used": int(v.size),
            "recovered": bool(p_value <= f["alpha"])}


def _fit_fractional(v, cfg):
    """Single-event cluster for unrounded (fractional) files, e.g. AMT23.
    Inputs: positive values, cfg['dl_fit']. Outputs: dict."""
    f = cfg["dl_fit"]
    v = np.sort(v)
    cluster = v[v < f["cluster_factor"] * v[0]]
    step = float(np.median(cluster))
    spread = float((cluster.max() - cluster.min()) / step)
    ok = cluster.size >= f["min_cluster"] and spread <= f["max_cluster_spread"]
    return {"method": "single_event_cluster", "step": step,
            "step_range": (float(cluster.min()), float(cluster.max())),
            "cluster_rel_spread": spread, "n_used": int(cluster.size),
            "recovered": bool(ok)}


def fit_quantisation_step(abundance, cfg):
    """Infer the one-event abundance step (= DL) and analysed volume V.

    Inputs: abundance (array, cells mL-1; NaN and 0 ignored); cfg with
    'dl_fit'. Outputs: dict with 'step' (cells mL-1), 'volume_ml' (= 1/step),
    'recovered' (bool) and fit diagnostics. If the step is not recovered,
    'step' and 'volume_ml' are NaN: that is the fallback the tests trigger
    (S1.7), and the caller then uses the cruise's configured fallback DL.
    """
    a = np.asarray(abundance, float)
    a = a[np.isfinite(a) & (a > 0)]
    if np.allclose(a, np.round(a)):
        res = _fit_integer(a[a < cfg["dl_fit"]["vmax"]], cfg)
    else:
        res = _fit_fractional(a, cfg)
    if not res["recovered"]:
        res["step"] = np.nan
    res["volume_ml"] = 1.0 / res["step"] if np.isfinite(res["step"]) else np.nan
    return res


# --------------------------------------------------------------------------
# HyperSAS Level-2 .sav reader (Step P0)
# --------------------------------------------------------------------------

# S1.2 P0: columns 0-13 ancillary, 14-154 spectrum (306.0-796.0 nm at
# 3.5 nm), 155-157 THS compass, pitch, roll. Identical in all four matrices.
HSAS_ANCILLARY = ("ship_start_time", "hour_utc", "lat", "lon", "pressure", "par",
                  "wind_dir", "wind_speed", "ship_orientation", "salinity",
                  "sst_hsas", "delta_azimuth", "azimuth", "solar_zenith")
HSAS_TAIL = ("ths_compass", "pitch", "roll")
HSAS_WAVELENGTH = 306.0 + 3.5 * np.arange(141)
HSAS_MATRICES = {"lt": "matrix_lt", "li": "matrix_li", "es": "matrix_es",
                 "rrs_provider": "matrix_rrs"}


def hsas_path(day, cfg):
    """Inputs: day (datetime-like), cfg. Outputs: path of that day's .sav,
    <AMT_ROOT>/AMT24/Radiometry/level2/<yyyyddd>/AMT24_HSAS_<yyyy-ddd>.sav."""
    t = pd.Timestamp(day)
    ydoy = f"{t.year}{t.day_of_year:03d}"
    return f"{cfg['AMT_ROOT']}/AMT24/Radiometry/level2/{ydoy}/AMT24_HSAS_{t.year}-{t.day_of_year:03d}.sav"


def _as_rows(m):
    """Inputs: one matrix from readsav. Outputs: float array (n_spectra, 158).
    readsav reverses IDL's dimension order, so accept either orientation."""
    m = np.asarray(m, float)
    if m.shape[1] != 158 and m.shape[0] == 158:
        m = m.T
    if m.shape[1] != 158:
        raise ValueError(f"HSAS matrix has shape {m.shape}, expected (n, 158)")
    return m


def tidy_hsas(mats, day):
    """Turn the four raw matrices of one day into a tidy Dataset.

    Inputs: mats (dict with matrix_lt, matrix_li, matrix_es, matrix_rrs);
    day (date of the file, UTC). Outputs: xarray.Dataset on (time,
    wavelength) with lt, li, es, rrs_provider and the ancillary columns on
    (time). No downstream code indexes raw columns.
    """
    rows = {k: _as_rows(mats[v]) for k, v in HSAS_MATRICES.items()}
    ref = rows["lt"]
    time = pd.Timestamp(day).normalize() + pd.to_timedelta(ref[:, 1], "h")
    ds = xr.Dataset(coords={"time": time,
                            "wavelength": ("wavelength", HSAS_WAVELENGTH, {"units": "nm"})})
    for k, m in rows.items():
        ds[k] = (("time", "wavelength"), m[:, 14:155])
    for i, name in enumerate(HSAS_ANCILLARY):
        ds[name] = ("time", ref[:, i])
    for i, name in enumerate(HSAS_TAIL):
        ds[name] = ("time", ref[:, 155 + i])
    # Units are not in the files; inferred at checkpoint 2 (PAR / int(Es) and
    # clear-day Rrs magnitudes) and stated in DEFAULT_PIPELINE['hsas_units'].
    for k, u in (("es", "uW cm-2 nm-1"), ("lt", "uW cm-2 nm-1 sr-1"),
                 ("li", "uW cm-2 nm-1 sr-1"), ("rrs_provider", "sr-1")):
        ds[k].attrs["units"] = u
    return ds


def read_hsas_day(day, cfg):
    """Inputs: day (datetime-like), cfg. Outputs: tidy Dataset from tidy_hsas,
    or None if the day has no file (DOY 267, 273, 298 are known gaps)."""
    path = hsas_path(day, cfg)
    try:
        return tidy_hsas(readsav(path), day)
    except FileNotFoundError:
        return None


def list_hsas_files(cfg):
    """Inputs: cfg. Outputs: dict date (pandas.Timestamp, UTC midnight) ->
    path of every AMT24 HyperSAS .sav found under Radiometry/level2."""
    pattern = os.path.join(cfg["AMT_ROOT"], "AMT24", "Radiometry", "level2",
                           "*", "AMT24_HSAS_*.sav")
    out = {}
    for path in glob.glob(pattern):
        m = re.search(r"AMT24_HSAS_(\d{4})-(\d{3})\.sav$", path)
        if m:
            day = pd.Timestamp(f"{m.group(1)}-01-01") + pd.Timedelta(days=int(m.group(2)) - 1)
            out[day] = path
    return dict(sorted(out.items()))


def _unit_diagnostics(mats, max_zenith=70.0):
    """Two physical checks on the stored units, for spectra with θ0 < 70°.

    - Li/Es at ~550 nm: a uniform overcast sky gives 1/pi = 0.32 sr-1 and
      clear skies ~0.02-0.05 sr-1; a day well above 0.32 has a problem.
    - PAR column / integral of Es over 400-700 nm: ~4.6 per W m-2, i.e.
      ~0.046 if Es is stored in uW cm-2 nm-1 (all 37 days: 0.044-0.047).
    Inputs: raw matrices dict. Outputs: dict of two medians (NaN if no data).
    """
    es, li = _as_rows(mats["matrix_es"]), _as_rows(mats["matrix_li"])
    ok = es[:, 13] < max_zenith
    if not ok.any():
        return {"li_over_es_550": np.nan, "par_over_int_es": np.nan}
    j = 14 + int(np.argmin(np.abs(HSAS_WAVELENGTH - 550.0)))
    band = (HSAS_WAVELENGTH >= 400) & (HSAS_WAVELENGTH <= 700)
    int_es = np.trapezoid(es[ok][:, 14:155][:, band], HSAS_WAVELENGTH[band], axis=1)
    return {"li_over_es_550": float(np.median(li[ok, j] / es[ok, j])),
            "par_over_int_es": float(np.median(es[ok, 5] / int_es))}


def hsas_inventory(cfg):
    """Count spectra per day and run the unit diagnostics, one file at a time.

    Inputs: cfg. Outputs: DataFrame with one row per calendar day from the
    first to the last file: date, doy, present, n_spectra, t_first, t_last
    (UTC), li_over_es_550, par_over_int_es (see _unit_diagnostics). Days
    without a file have present = False and n_spectra = 0.
    """
    files = list_hsas_files(cfg)
    days = pd.date_range(min(files), max(files), freq="D")
    rows = []
    for d in days:
        row = {"date": d, "doy": d.day_of_year, "present": d in files,
               "n_spectra": 0, "t_first": pd.NaT, "t_last": pd.NaT,
               "li_over_es_550": np.nan, "par_over_int_es": np.nan}
        if row["present"]:
            mats = readsav(files[d])
            hour = _as_rows(mats["matrix_lt"])[:, 1]
            row.update(n_spectra=hour.size,
                       t_first=d + pd.Timedelta(hours=float(hour.min())),
                       t_last=d + pd.Timedelta(hours=float(hour.max())),
                       **_unit_diagnostics(mats))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Jordan et al. 2025 underway netCDF (S1.4)
# --------------------------------------------------------------------------

def read_jordan_sst(cfg):
    """Read the AMT24 underway SST from the Jordan et al. 2025 netCDF.

    Inputs: cfg with 'AMT_ROOT', 'jordan_file', 'jordan_sst_var'. Outputs:
    DataFrame with 'time' (UTC, datetime64), 'sst' (degC), 'lat', 'lon',
    sorted by time, rows with no time or no SST dropped. Only the needed
    variables are read (the file also holds IOP and HPLC data).
    """
    path = os.path.join(cfg["AMT_ROOT"], cfg["jordan_file"])
    with xr.open_dataset(path) as ds:
        if ds[cfg["jordan_sst_var"]].attrs.get("units") != "degC":
            raise ValueError(f"{cfg['jordan_sst_var']} units are not degC")
        df = pd.DataFrame({"time": ds["time"].values,
                           "sst": ds[cfg["jordan_sst_var"]].values,
                           "lat": ds["uway_lat"].values, "lon": ds["uway_lon"].values})
    df = df[df["time"].notna() & np.isfinite(df["sst"])]
    return df.sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------
# Brewin et al. 2023 AMT optics compilation (S1.5)
# --------------------------------------------------------------------------

BREWIN_WAVELENGTH = np.arange(400.0, 701.0, 2.0)          # 151 bands
BREWIN_QC = {   # carried through for stratified reporting, not used as filters
    "cloud_index": "Visual cloud index (-1 = not mentioned; 0 = clear (sunny /  partial cloud); 1 = overcast (cloudy))",
    "glint_index": "Visual glint index (0 = not mentioned or low or still; 1 = glint mentioned as a problem)",
    "pitch_sd": "Pitch Standard deviation [deg]",
    "roll_sd": "Roll Standard deviation [deg]",
    "li_es_750": "Ratio Li(750)/Es(750)",
    "solar_zenith": "Solar Zenith Angle [deg]",
    "wind_speed": "Wind Speed [m/s]",
}


def read_brewin(cfg):
    """Read the Brewin et al. 2023 compilation for the transfer cruises.

    Inputs: cfg with 'AMT_ROOT', 'brewin_file', 'transfer_cruises'.
    Outputs: (meta DataFrame: cruise ('AMT23'...), time (UTC), lat, lon,
    sst (Temperature above Secchi depth), sst_method (1 profiler, 2
    underway), the BREWIN_QC columns, usable (all 151 bands present);
    rrs (n, 151) uncorrected Rrs, sr-1; unc_pct (n, 151) signed relative
    uncertainty in %). The -999 sentinel becomes NaN. The BRDF-corrected
    columns are not read (S1.5: the AMT24 pipeline applies no BRDF
    correction).
    """
    df = pd.read_csv(os.path.join(cfg["AMT_ROOT"], cfg["brewin_file"]))
    df = df[df["AMT Cruise"].isin([int(c[3:]) for c in cfg["transfer_cruises"]])]
    df = df.replace(-999, np.nan).reset_index(drop=True)
    wl = BREWIN_WAVELENGTH.astype(int)
    rrs = df[[f"Rrs({w}) [1/sr]" for w in wl]].to_numpy(float)
    unc = df[[f"Rrs({w}) Uncertainty [%]" for w in wl]].to_numpy(float)
    meta = pd.DataFrame({
        "cruise": "AMT" + df["AMT Cruise"].astype(str),
        "time": pd.to_datetime(df["Year-Month-Day"] + " " + df["Time [GMT]"], format="%Y-%m-%d %H:%M"),
        "lat": df["Latitude [deg+veN]"].astype(float), "lon": df["Longitude [deg+veE]"].astype(float),
        "sst": df["Temperature above Secchi depth [degC]"].astype(float),
        "sst_method": df["CTD Method (1=Profiler; 2=Underway)"],
        **{k: df[v] for k, v in BREWIN_QC.items()}})
    meta["usable"] = np.isfinite(rrs).all(axis=1)
    return meta, rrs, unc
