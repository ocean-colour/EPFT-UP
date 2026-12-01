"""Stage 1 pipeline (cf_design.md, S1.2-S1.5).

Contents so far: DEFAULT_PIPELINE, the Step P5 label rules (bottle flags,
<=10 m shallowest bottle, sample time, censoring, detection limits, counts)
the Step P1 geometry screen, Step P2 (1-minute glint selection, L1 glint
fit, Rrs) and Step P3 spectral QC (using the shared Step P4 resampler from
epft_up.moana). Binning, sigma_Rrs, SST and the transfer set are added at
later checkpoints.
"""
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd
import xarray as xr

from epft_up.claude_fun import io as cf_io
from epft_up.claude_fun.contract import check_contract

DEFAULT_PIPELINE = {
    # A6: every cruise sits under $OS_COLOR/AMT.
    "AMT_ROOT": os.path.join(os.environ.get("OS_COLOR", ""), "AMT"),
    "afc_files": {
        "AMT23": "AMT23/AMT23_JR20131005_AFC_Dataset.csv",
        "AMT24": "AMT24/AMT24_JR20140922_AFC_Dataset.csv",
        "AMT25": "AMT25/AMT25_JR15001_AFC_Dataset.csv",
        "AMT28": "AMT28/AMT28_JR18001_AFC_Dataset.csv",
    },
    # BODC series 2009640 (AMT24 AFC) documentation; note 700 = Syn, 701 = Pro.
    "bodc_taxon_codes": {"P701A90Z": "pro", "P700A90Z": "syn", "PYEUA00A": "peuk"},
    # Header prefixes of the metadata columns, checked against the real
    # AMT23/24 headers (Billy, 2026-11-09); read_afc raises if one is missing.
    "afc_meta_prefixes": {
        "cruise": ["Cruise"],
        "station": ["Orig_stn"],      # ship CTD cast number, e.g. CTD001
        "time": ["Date", "Time", "yyyy", "dd/mm"],
        "lat": ["Lat"],
        "lon": ["Lon"],
        "depth": ["Depth", "Bot_Depth", "Sample_Depth"],
        "bottle_flag": ["Bot_Flag", "Bottle_Flag", "Bottle flag", "BotFlag"],
    },
    "afc_time_format": "%d/%m/%Y %H:%M",          # S1.2 P5: GMT, cast start
    # S1.2 P5 rule 1: 'N' = null. PROPOSED (Q4): any other non-blank QV flag
    # is also treated as missing and counted in the attrition table.
    "afc_missing_flags": ("N",),
    # Checkpoint 2/3: DOY 266 is pre-departure; its Li/Es exceeds the
    # overcast limit and its provider Rrs is ~10x too high. Excluded from all
    # radiometry; it has no FCM samples.
    "exclude_radiometry_doy": (266,),   # approved by Billy (checkpoint 3)
    # Step P1 (Lange et al. 2.3, steps 3-4); all inequalities strict.
    "tilt_max_deg": 5.0,
    "zenith_range_deg": (10.0, 80.0),
    "dphi_range_deg": (50.0, 170.0),
    # File Delta-phi must equal +-(sensor azimuth - solar azimuth) to within
    # this many degrees (median absolute difference) for the convention check.
    "dphi_convention_tol_deg": 1.0,
    # Step P2 (Lange): NIR window for the 1-min selection and the glint fit
    # (on the 3.5 nm grid: 750.5-796.0 nm, 14 bands), bounds of the fit.
    "nir_window_nm": (750.0, 800.0),
    "rho_sky_bounds": (0.0, 0.1),
    "selection_interval": "1min",
    # Checkpoint 4 (Billy, option c): Rrs keeps Lange's L_NIR >= 0 bound; the
    # difference to the unbounded fit (glint_ambiguity) is a glint-model
    # uncertainty that enters sigma_Rrs at Step 7 (deviation from S1.3's
    # max(sigma_bin, sigma_floor); combination rule decided at Step 7).
    "sigma_include_glint_ambiguity": True,
    # Checkpoint 5 (Billy): drop 1-min spectra whose rho_sky fit sits at the
    # 0.1 bound (55 of 8,453 QC-passed; deviation from Lange, recorded).
    "drop_rho_at_upper_bound": True,
    # Step P3 (Lange): no negative Rrs in 400-700 nm on the native grid;
    # |d2Rrs/dl2| <= 2e-4 sr-1 nm-2 in 610-660 nm on a temporary 2 nm resample.
    "negative_check_nm": (400.0, 700.0),
    "d2_max": 2e-4,
    "d2_window_nm": (610.0, 660.0),
    # Step P4: MOANA grid 414-660 nm at 2 nm (124 bands), start/stop/step.
    "moana_grid_nm": (414.0, 660.0, 2.0),
    # S1.3 diagnostic: robust NIR spread of corrected Rrs vs sigma_abs.
    "sigma_abs": 8.2e-5,
    "sigma_rel": 0.027,
    # S1.4 / Step P5: Jordan et al. 2025 underway SST (primary), linearly
    # interpolated in time; no SST across a Jordan gap > 30 min (approved).
    "jordan_file": "AMT24/amt24_final_with_debiased_chl.nc",
    "jordan_sst_var": "uway_sst",
    "sst_max_gap_min": 30.0,
    # Checkpoint 6 (Billy): where Jordan has no SST (before 26 Sep 05:11,
    # after 31 Oct 16:58, and gaps > 30 min) use the HSAS column, which agrees
    # with Jordan to +-0.003 degC (16-84 %) wherever both exist and is
    # continuous with its neighbours on the fallback-only days (268, 292, 302,
    # 305). Source stored per sample. Deviation from S1.4 (HSAS was to be a
    # cross-check only); the two are evidently the same ship's underway feed.
    "sst_fallback_hsas": True,
    "sst_valid_range": (-2.0, 35.0),
    "max_depth_m": 10.0,                          # Q&A #33
    # Step P5 binning (Q&A #32): median of QC-passed 1-min spectra within
    # +-15 min of the FCM sample time; 0 = Lange-strict (same minute only).
    "match_window_min": 15.0,
    # Checkpoint 7 (Billy): keep bins with any number of members; n_in_bin
    # is stored as a weight/QC field (S1.2 P5 sets no minimum).
    "min_in_bin": 1,
    # S1.5 transfer set: Brewin et al. 2023 optics + AFC labels, matched to a
    # cast within |dt| <= 1.5 h and <= 10 km (nearest in time).
    "transfer_cruises": ("AMT23", "AMT25", "AMT28"),
    "brewin_file": "AMT24/BODC_data_AMT_modern_and_historical_optical_observations.csv",
    "transfer_max_dt_h": 1.5,
    "transfer_max_dist_km": 10.0,
    # Checkpoint 8 (Billy, option b): the transfer sigma gets the AMT24 glint
    # term too, as the median glint ambiguity of the QC-passed AMT24 1-min
    # spectra per band, resampled to the Brewin grid:
    # sigma = max(sigma_file, sqrt(sigma_floor^2 + glint_ref^2)), mirroring
    # training (sigma_file in the role of sigma_bin). Deviation from S1.5.
    "transfer_glint_term": True,
    # Lange et al.'s AMT24 window (A1.1), stored as a flag for Stage 4.
    "lange_window": ("2014-09-30", "2014-11-01"),
    "sample_time_offset_min": 45.0,               # cast start -> surface bottle
    "daylight_solar_hours": (9.0, 17.0),          # Step P3: [09:00, 17:00] solar time
    "amt24_absent_radiometry_doy": (267, 273, 298),   # S1.2 P0
    "amt24_n_spectra": 993417,                        # S1.2 P0, all .sav files
    # Inferred at checkpoint 2 (not stated in the files): PAR / int(Es) is
    # 0.044-0.047 on all 37 days (= 4.4-4.7 per W m-2), and clear-day spectra
    # give gyre Rrs(443) ~ 0.009 sr-1 with no rescaling. No conversion applied.
    "hsas_units": {"es": "uW cm-2 nm-1", "lt": "uW cm-2 nm-1 sr-1",
                   "li": "uW cm-2 nm-1 sr-1"},
    # Step P5 table: one-event step = DL (cells mL-1); V = 1/step (mL).
    # Values from the checkpoint-1 fits, approved by Billy 2026-11-09.
    # AMT28 is low confidence: p ~ 0.01, the fit rests mainly on the value-3
    # bin and under-predicts value 2; PML confirmation of V is still requested.
    "dl_step": {"AMT23": 1.37, "AMT24": 1.38, "AMT25": 1.296, "AMT28": 1.521},
    "dl_fit": {
        "vmax": 20,            # S1.2 P5: fit values below 20 cells mL-1
        # PROPOSED (Q9): only steps > 1 are tested. A step below 1 leaves every
        # integer reachable, and in simulations such fits pass the null test
        # as often by chance as when real (see checkpoint-1 notes).
        "step_min": 1.05, "step_max": 2.0, "step_res": 0.002,
        "shape_range": 6.0, "n_shape": 13,   # smooth log-quadratic density
        "eps": 0.01,           # stray-value fraction (Q6, approved)
        # Per-sample spread of the one-event step: AMT23's fractional values
        # show 1.31-1.40 around 1.37, i.e. +-3.4 %. PROPOSED (Q8).
        "rel_jitter": 0.035, "n_jitter": 15,
        "near_equal_dloglik": 1.0,
        # Q6 (approved): recovered only if the gain over step = 1 beats
        # unquantised simulations (look-elsewhere over the step grid).
        "n_null": 200, "alpha": 0.01, "null_seed": 0,
        "cluster_factor": 1.5,       # fractional files: one-event cluster
        "min_cluster": 5,
        "max_cluster_spread": 0.10,  # AMT23 cluster 1.31-1.40 is 0.066
    },
}


def afc_path(cruise, cfg):
    """Inputs: cruise name ('AMT24'), cfg. Outputs: absolute AFC CSV path."""
    return os.path.join(cfg["AMT_ROOT"], cfg["afc_files"][cruise])


def select_surface_samples(df, cfg):
    """Step P5: drop flagged bottles, then keep the shallowest <=10 m bottle.

    Inputs: df from io.read_afc; cfg. Outputs: (surface DataFrame with one row
    per station, attrition dict of counts). Order PROPOSED (Q7): flags are
    applied first, so a flagged surface bottle falls back to the next valid
    bottle <= 10 m; ties at equal depth keep the first row in file order.
    """
    att = {"bottles": len(df), "stations": df["station"].nunique()}
    ok = df[df["bottle_flag"] == 0]
    att["bottles_flag0"] = len(ok)
    shallow = ok[ok["depth"] <= cfg["max_depth_m"]]
    att["stations_with_valid_bottle_le_max_depth"] = shallow["station"].nunique()
    surf = (shallow.sort_values(["station", "depth"], kind="stable")
                   .groupby("station", sort=False).head(1))
    att["depth_ties"] = int(shallow.duplicated(["station", "depth"]).sum())
    return surf.sort_values("time_cast").reset_index(drop=True), att


def add_sample_time(df, cfg):
    """Inputs: df with time_cast; cfg. Outputs: copy with 'time' = FCM sample
    time = cast start + 45 min (the surface bottle closes at the end of the
    upcast; S1.2 P5 'Sample time')."""
    out = df.copy()
    out["time"] = out["time_cast"] + pd.to_timedelta(cfg["sample_time_offset_min"], "min")
    return out


def solar_time_hours(time, lon):
    """Inputs: time (datetime-like, UTC), lon (deg E). Outputs: solar time in
    hours, UTC + lon/15 (S1.2 P3: the definition used for Lange's 'local')."""
    t = pd.DatetimeIndex(time)
    utc = t.hour + t.minute / 60.0 + t.second / 3600.0
    return np.mod(utc + np.asarray(lon) / 15.0, 24.0)


def daylight_mask(df, cfg):
    """Inputs: df with 'time' (sample time) and 'lon'; cfg. Outputs: bool array,
    True where the solar time is in [09:00, 17:00] (closed, as in Step P3 and
    epft_up.moana)."""
    lo, hi = cfg["daylight_solar_hours"]
    st = solar_time_hours(df["time"], df["lon"])
    return (st >= lo) & (st <= hi)


def radiometry_day_mask(df, cfg, days=None):
    """Inputs: AMT24 df with 'time'; cfg; days (optional iterable of dates
    that have a HyperSAS file, e.g. from io.hsas_inventory). Outputs: bool
    array, False on days without radiometry. Without ``days`` the known absent
    DOYs from the config are used (checkpoint 1); the pipeline passes the
    inventory, and a test checks that both agree."""
    t = pd.DatetimeIndex(df["time"])
    if days is None:
        return ~np.isin(t.day_of_year, cfg["amt24_absent_radiometry_doy"])
    return np.isin(t.normalize(), pd.DatetimeIndex(days))


def wrap180(angle):
    """Inputs: angles (deg). Outputs: the same angles wrapped to [-180, 180)."""
    return (np.asarray(angle, float) + 180.0) % 360.0 - 180.0


def tilt_deg(pitch, roll):
    """Step P1: sensor tilt from pitch and roll (deg), acos(cos p * cos r),
    the angle between the sensor's vertical and true vertical.
    Inputs: pitch, roll (deg, arrays). Outputs: tilt (deg)."""
    c = np.cos(np.radians(pitch)) * np.cos(np.radians(roll))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def dphi_convention(ds, cfg):
    """Check the sign convention of the file's Delta-azimuth column.

    Compares it with the sensor azimuth (the 'ship_orientation' column) minus
    the solar azimuth ('azimuth' column), and with the sign-flipped version.
    Inputs: tidy HSAS Dataset (one day), cfg. Outputs: dict with the median
    absolute difference for each sign and the verdict 'sensor_minus_sun'
    (Lange's convention), 'sun_minus_sensor' or 'unresolved'.
    """
    file_dphi = ds["delta_azimuth"].values
    computed = wrap180(ds["ship_orientation"].values - ds["azimuth"].values)
    same = float(np.median(np.abs(wrap180(file_dphi - computed))))
    flip = float(np.median(np.abs(wrap180(file_dphi + computed))))
    tol = cfg["dphi_convention_tol_deg"]
    verdict = ("sensor_minus_sun" if same < tol else
               "sun_minus_sensor" if flip < tol else "unresolved")
    return {"mad_same_deg": same, "mad_flipped_deg": flip, "verdict": verdict}


def geometry_screen(ds, cfg):
    """Step P1: tilt, solar-zenith and relative-azimuth screens for one day.

    Inputs: tidy HSAS Dataset, cfg. Outputs: dict of boolean arrays over the
    spectra: 'tilt_ok', 'zenith_ok', 'dphi_ok' and 'keep' (all three), plus
    float arrays 'tilt' and 'abs_dphi' (deg). Screens on |Delta-phi| of the
    file column, which is valid for either sign (the convention check is a
    recorded unit check, run separately).
    """
    tilt = tilt_deg(ds["pitch"].values, ds["roll"].values)
    zen = ds["solar_zenith"].values
    adphi = np.abs(wrap180(ds["delta_azimuth"].values))
    z0, z1 = cfg["zenith_range_deg"]
    d0, d1 = cfg["dphi_range_deg"]
    out = {"tilt": tilt, "abs_dphi": adphi,
           "tilt_ok": tilt < cfg["tilt_max_deg"],
           "zenith_ok": (zen > z0) & (zen < z1),
           "dphi_ok": (adphi > d0) & (adphi < d1)}
    out["keep"] = out["tilt_ok"] & out["zenith_ok"] & out["dphi_ok"]
    return out


def geometry_attrition(screen):
    """Inputs: dict from geometry_screen. Outputs: ordered dict of counts
    raw -> tilt -> geometry (zenith and Delta-phi), as in S1.6."""
    return {"raw": int(screen["tilt_ok"].size),
            "tilt": int(screen["tilt_ok"].sum()),
            "geometry": int(screen["keep"].sum())}


def nir_band_mask(wavelength, cfg):
    """Inputs: wavelength array (nm), cfg. Outputs: bool mask of the NIR
    window used by the 1-min selection and the glint fit."""
    lo, hi = cfg["nir_window_nm"]
    return (np.asarray(wavelength) >= lo) & (np.asarray(wavelength) <= hi)


def one_minute_select(ds, keep, cfg):
    """Step P2.1: within each 1-min interval keep the spectrum with the
    smallest mean Lt over the NIR window (the first glint filter).

    Inputs: tidy HSAS Dataset (one day); keep (bool array, the Step P1
    flag); cfg. Outputs: integer indices into ds of the selected spectra,
    one per interval that has at least one kept spectrum, in time order.
    """
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return idx
    nir = ds["lt"].values[idx][:, nir_band_mask(ds["wavelength"].values, cfg)].mean(axis=1)
    minute = pd.DatetimeIndex(ds["time"].values[idx]).floor(cfg["selection_interval"])
    df = pd.DataFrame({"i": idx, "nir": nir, "minute": minute})
    best = df.loc[df.groupby("minute", sort=True)["nir"].idxmin(), "i"]
    return np.sort(best.to_numpy())


def _l1_objective(lt, li, rho, lnir):
    """Inputs: lt, li (n, nb); rho, lnir (n, k) candidates. Outputs: (n, k)
    sum over bands of |lt - rho*li - lnir|."""
    r = lt[:, None, :] - rho[..., None] * li[:, None, :] - lnir[..., None]
    return np.abs(r).sum(axis=-1)


def _l1_candidates(lt, li, rho_max, lnir_bounded=True):
    """Every vertex where the L1 optimum can sit (the objective is convex and
    piecewise linear in (rho, L_NIR)): lines through two bands, one band's
    zero-residual line meeting a bound (rho = 0, rho = rho_max and, if
    bounded, L_NIR = 0), and the corners. Inputs: lt, li (n, nb); rho_max;
    lnir_bounded (False drops L_NIR >= 0, for diagnostics only). Outputs:
    rho, lnir arrays (n, k), infeasible ones set to NaN."""
    n, nb = lt.shape
    i, j = np.triu_indices(nb, k=1)
    dli = li[:, i] - li[:, j]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_p = (lt[:, i] - lt[:, j]) / dli
        rho_z = lt / li
    lnir_p = lt[:, i] - rho_p * li[:, i]
    rho = [rho_p, np.zeros((n, nb)), np.full((n, nb), rho_max)]
    lnir = [lnir_p, lt, lt - rho_max * li]
    if lnir_bounded:
        rho += [rho_z, np.zeros((n, 1)), np.full((n, 1), rho_max)]
        lnir += [np.zeros((n, nb)), np.zeros((n, 2))]
    rho, lnir = np.concatenate(rho, axis=1), np.concatenate(lnir, axis=1)
    bad = ~np.isfinite(rho) | (rho < 0) | (rho > rho_max) | ~np.isfinite(lnir)
    if lnir_bounded:
        bad |= lnir < 0
    rho[bad], lnir[bad] = np.nan, np.nan
    return rho, lnir


def l1_glint_fit(lt_nir, li_nir, cfg, lnir_bounded=True):
    """Step P2.2: min over rho_sky, L_NIR of sum |Lt - rho*Li - L_NIR| over
    the NIR window, with rho_sky in [0, 0.1] and L_NIR >= 0.

    Exact: the optimum of a convex piecewise-linear objective lies on a
    vertex, so every vertex is evaluated (vectorised over spectra). Ties
    (flat optimum) go to the smallest rho_sky. Inputs: lt_nir, li_nir (n, nb)
    arrays; cfg; lnir_bounded (False lifts L_NIR >= 0; diagnostics only,
    the pipeline always uses the bound). Outputs: dict of (n,) arrays
    'rho_sky', 'l_nir', 'l1_cost'.
    """
    lo, hi = cfg["rho_sky_bounds"]
    if lo != 0.0:
        raise ValueError("l1_glint_fit assumes a lower rho_sky bound of 0")
    lt, li = np.asarray(lt_nir, float), np.asarray(li_nir, float)
    rho, lnir = _l1_candidates(lt, li, hi, lnir_bounded)
    cost = _l1_objective(lt, li, np.nan_to_num(rho), np.nan_to_num(lnir))
    cost[np.isnan(rho)] = np.inf
    cost = np.round(cost, 12)                       # exact ties -> smallest rho
    order = np.lexsort((np.nan_to_num(rho, nan=np.inf), cost), axis=-1)[:, 0]
    rows = np.arange(lt.shape[0])
    return {"rho_sky": rho[rows, order], "l_nir": lnir[rows, order],
            "l1_cost": cost[rows, order]}


def glint_correct(ds, sel, cfg):
    """Step P2: glint-correct the selected 1-min spectra.

    Inputs: tidy HSAS Dataset (one day), sel (indices from
    one_minute_select), cfg. Outputs: Dataset on (time, wavelength) with
    'rrs' (= (Lt - rho*Li - L_NIR)/Es, sr-1), 'rrs_provider' (cross-check
    channel), 'rho_sky', 'l_nir' (as Lt), 'l1_cost', 'es', and the ancillary
    columns needed downstream.
    """
    sub = ds.isel(time=sel)
    m = nir_band_mask(sub["wavelength"].values, cfg)
    fit = l1_glint_fit(sub["lt"].values[:, m], sub["li"].values[:, m], cfg)
    lw = (sub["lt"].values - fit["rho_sky"][:, None] * sub["li"].values
          - fit["l_nir"][:, None])
    out = sub[["lt", "li", "es", "rrs_provider", "lat", "lon", "solar_zenith", "delta_azimuth",
               "sst_hsas", "wind_speed"]].copy()
    out["rrs"] = (("time", "wavelength"), lw / sub["es"].values, {"units": "sr-1"})
    out["rho_sky"] = ("time", fit["rho_sky"])
    out["l_nir"] = ("time", fit["l_nir"], {"units": "uW cm-2 nm-1 sr-1"})
    out["l1_cost"] = ("time", fit["l1_cost"])
    # Checkpoint 4 diagnostics (no effect on rrs): the fit with L_NIR allowed
    # below zero, so (rho_free - rho)*Li + (l_nir_free - l_nir) over Es gives
    # the glint-model ambiguity per band; and the rho_sky upper-bound flag.
    free = l1_glint_fit(sub["lt"].values[:, m], sub["li"].values[:, m], cfg, lnir_bounded=False)
    out["rho_sky_free"] = ("time", free["rho_sky"])
    out["l_nir_free"] = ("time", free["l_nir"], {"units": "uW cm-2 nm-1 sr-1"})
    out["rho_at_upper_bound"] = ("time", fit["rho_sky"] >= cfg["rho_sky_bounds"][1] - 1e-9)
    return out


def glint_ambiguity(ds):
    """Rrs(bounded L_NIR) - Rrs(unbounded L_NIR) per spectrum and band.
    Inputs: Dataset from glint_correct. Outputs: DataArray (time, wavelength),
    sr-1; zero where the bound is not active."""
    d = ((ds["rho_sky_free"] - ds["rho_sky"]) * ds["li"]
         + (ds["l_nir_free"] - ds["l_nir"])) / ds["es"]
    return d.assign_attrs(units="sr-1")


def process_day_p1_p2(ds, cfg):
    """Steps P1-P2 for one day. Inputs: tidy HSAS Dataset, cfg. Outputs:
    (1-min Dataset from glint_correct, attrition dict raw -> tilt ->
    geometry -> glint_selected)."""
    sc = geometry_screen(ds, cfg)
    sel = one_minute_select(ds, sc["keep"], cfg)
    att = geometry_attrition(sc)
    att["glint_selected"] = int(sel.size)
    return glint_correct(ds, sel, cfg), att


def moana_grid(cfg):
    """Inputs: cfg. Outputs: the MOANA wavelength grid (nm), 414-660 @ 2 nm."""
    lo, hi, step = cfg["moana_grid_nm"]
    return np.arange(lo, hi + step / 2, step)


def shared_resampler():
    """Step P4: the one resampler shared with epft_up.moana (design: one
    implementation, one set of tests). Imported on first use so Steps P1-P2
    still run if epft_up.moana cannot be imported. Outputs: the function
    resample_to_moana(rrs, wave_in, wave_out)."""
    try:
        from epft_up.moana.pipeline import resample_to_moana
    except ImportError as e:
        raise ImportError(
            "Step P4 needs the shared resampler epft_up.moana.pipeline."
            f"resample_to_moana, which failed to import: {e}") from e
    return resample_to_moana


def second_derivative_max(rrs, wavelength, cfg, resampler=None):
    """Step P3.3: max |d2Rrs/dl2| over 610-660 nm per spectrum, evaluated on a
    temporary 2 nm resample (interpolate-then-QC, as Lange); the resample is
    discarded. Inputs: rrs (n, w) native; wavelength (w,); cfg; resampler
    (default: shared_resampler()). Outputs: (n,) array, sr-1 nm-2 (inf where
    the resample is not finite)."""
    resample = resampler or shared_resampler()
    grid = moana_grid(cfg)
    r2 = resample(np.asarray(rrs, float), np.asarray(wavelength, float), grid)
    h = grid[1] - grid[0]
    d2 = (r2[:, 2:] - 2 * r2[:, 1:-1] + r2[:, :-2]) / h ** 2
    mid = grid[1:-1]
    lo, hi = cfg["d2_window_nm"]
    win = (mid >= lo) & (mid <= hi)
    out = np.abs(d2[:, win]).max(axis=1)
    out[~np.isfinite(r2).all(axis=1)] = np.inf
    return out


def spectral_qc(ds, cfg, resampler=None):
    """Step P3: Lange's three post-processing screens on the 1-min Rrs.

    Inputs: 1-min Dataset (from glint_correct: rrs, lon, time); cfg;
    resampler (see second_derivative_max). Outputs: dict of (n,) arrays:
    'solar_time' (h), 'time_ok' ([09:00, 17:00] solar), 'nonneg_ok' (no
    Rrs < 0 in 400-700 nm, native grid), 'd2_max', 'd2_ok', 'keep'; plus
    'rho_ok' when cfg['drop_rho_at_upper_bound'] (checkpoint-5 deviation).
    """
    wl = ds["wavelength"].values
    rrs = ds["rrs"].values
    st = solar_time_hours(ds["time"].values, ds["lon"].values)
    lo, hi = cfg["daylight_solar_hours"]
    n0, n1 = cfg["negative_check_nm"]
    vis = (wl >= n0) & (wl <= n1)
    d2 = second_derivative_max(rrs, wl, cfg, resampler)
    out = {"solar_time": np.asarray(st), "time_ok": (st >= lo) & (st <= hi),
           "nonneg_ok": ~(rrs[:, vis] < 0).any(axis=1) & np.isfinite(rrs[:, vis]).all(axis=1),
           "d2_max": d2, "d2_ok": d2 <= cfg["d2_max"]}
    out["keep"] = out["time_ok"] & out["nonneg_ok"] & out["d2_ok"]
    if cfg.get("drop_rho_at_upper_bound") and "rho_at_upper_bound" in ds:
        out["rho_ok"] = ~ds["rho_at_upper_bound"].values.astype(bool)
        out["keep"] = out["keep"] & out["rho_ok"]
    return out


def qc_attrition(qc):
    """Inputs: dict from spectral_qc. Outputs: ordered counts, applying the
    rules in Lange's order: glint_selected -> solar_time -> no_negative ->
    second_derivative, then (if enabled) rho_sky_below_bound (= QC)."""
    a = qc["time_ok"]
    b = a & qc["nonneg_ok"]
    c = b & qc["d2_ok"]
    out = {"glint_selected": int(a.size), "solar_time": int(a.sum()),
           "no_negative": int(b.sum()), "second_derivative": int(c.sum())}
    if "rho_ok" in qc:                      # checkpoint-5 deviation, own line
        out["rho_sky_below_bound"] = int((c & qc["rho_ok"]).sum())
    return out


def nir_robust_spread(ds, cfg):
    """S1.3 diagnostic: 1.4826 x MAD of corrected Rrs over 750-796 nm, where
    Lw ~ 0 in open-ocean water. These bands are also the glint-fit window, so
    this is a fit residual (2 of 14 degrees of freedom used) and slightly
    underestimates independent noise. Inputs: 1-min Dataset (QC-passed), cfg.
    Outputs: (per-spectrum spreads (n,), pooled spread over all values)."""
    m = nir_band_mask(ds["wavelength"].values, cfg)
    x = ds["rrs"].values[:, m]
    med = np.median(x, axis=1, keepdims=True)
    per = 1.4826 * np.median(np.abs(x - med), axis=1)
    pooled = 1.4826 * np.median(np.abs(x - np.median(x)))
    return per, float(pooled)


def interp_sst(times, jordan, cfg):
    """Step P5 / S1.4: Jordan uway_sst linearly interpolated to ``times``.

    Inputs: times (datetime-like); jordan (DataFrame from io.read_jordan_sst
    with 'time', 'sst'); cfg. Outputs: float array (degC), NaN outside the
    record or where the two bracketing Jordan samples are more than
    sst_max_gap_min apart (no interpolation across data gaps).
    """
    t = pd.DatetimeIndex(times).values.astype("datetime64[ns]").astype(np.int64)
    jt = jordan["time"].values.astype("datetime64[ns]").astype(np.int64)
    js = jordan["sst"].to_numpy(float)
    out = np.interp(t, jt, js, left=np.nan, right=np.nan)
    gap = cfg["sst_max_gap_min"] * 60e9
    k = np.clip(np.searchsorted(jt, t), 1, jt.size - 1)
    too_far = (jt[k] - jt[k - 1]) > gap          # bracketing samples too far apart
    exact = np.isin(t, jt)
    out[too_far & ~exact] = np.nan
    return out


def attach_sst(times, hsas_sst, jordan, cfg):
    """S1.4 SST for a set of times: Jordan primary, HSAS fallback (if enabled).

    Inputs: times (datetime-like, n); hsas_sst (n,) HSAS column values at
    those times (degC); jordan (DataFrame from io.read_jordan_sst); cfg.
    Outputs: dict of (n,) arrays 'sst' (degC), 'sst_jordan', 'sst_hsas',
    'sst_diff' (HSAS - Jordan, QC diagnostic) and 'sst_source' ('jordan',
    'hsas' or ''), with HSAS values outside sst_valid_range treated as NaN.
    """
    j = interp_sst(times, jordan, cfg)
    lo, hi = cfg["sst_valid_range"]
    h = np.asarray(hsas_sst, float).copy()
    h[(h < lo) | (h > hi)] = np.nan
    sst = j.copy()
    src = np.where(np.isfinite(j), "jordan", "").astype(object)
    if cfg.get("sst_fallback_hsas"):
        use = ~np.isfinite(j) & np.isfinite(h)
        sst[use] = h[use]
        src[use] = "hsas"
    return {"sst": sst, "sst_jordan": j, "sst_hsas": h, "sst_diff": h - j,
            "sst_source": src.astype(str)}


def label_arrays(df, step, fallback_dl=None):
    """Step P5 rules 1-2: abundances, censoring, DL and event counts.

    Inputs: surface df with columns pro, syn, peuk; step (cells mL-1 per
    event, or NaN if not recovered); fallback_dl (cells mL-1, used only if
    step is NaN). Outputs: dict of (sample, taxon) arrays 'abundance',
    'censored', 'dl', 'n_events'.
    """
    ab = df[["pro", "syn", "peuk"]].to_numpy(float)
    censored = ab == 0                         # zero = below detection
    known = np.isfinite(step)
    dl = np.full(ab.shape, step if known else fallback_dl, float)
    n = np.round(ab / step) if known else np.full(ab.shape, np.nan)
    return {"abundance": ab, "censored": censored, "dl": dl, "n_events": n}


def afc_surface_labels(cruise, cfg):
    """Read one cruise's AFC file and apply the Step P5 label rules.

    Inputs: cruise name, cfg. Outputs: (surface DataFrame with 'time' and
    label columns, attrition dict, DL-fit dict).
    """
    df = cf_io.read_afc(afc_path(cruise, cfg), cfg)
    fit = cf_io.fit_quantisation_step(df[["pro", "syn", "peuk"]].to_numpy().ravel(), cfg)
    surf, att = select_surface_samples(df, cfg)
    surf = add_sample_time(surf, cfg)
    labels = label_arrays(surf, cfg["dl_step"][cruise])
    for i, t in enumerate(["pro", "syn", "peuk"]):
        surf[t + "_censored"] = labels["censored"][:, i]
        surf[t + "_n_events"] = labels["n_events"][:, i]
    surf["dl"] = labels["dl"][:, 0]
    return surf, att, fit


# --------------------------------------------------------------------------
# Step P5 matchup and binning, sigma_Rrs (S1.3), member spectra
# --------------------------------------------------------------------------

def match_members(sample_times, stream_times, keep, cfg):
    """Indices of QC-passed 1-min spectra in each sample's window.

    Inputs: sample_times (n,), stream_times (m,) datetime-like; keep (m,)
    bool (QC flag); cfg['match_window_min'] (0 = same UTC minute, Lange-
    strict). Outputs: list of n int arrays (indices into the stream, time
    order).
    """
    st = pd.DatetimeIndex(stream_times)
    ok = np.flatnonzero(keep)
    w = cfg["match_window_min"]
    out = []
    for t in pd.DatetimeIndex(sample_times):
        if w == 0:
            sel = ok[st[ok].floor("1min") == t.floor("1min")]
        else:
            dt = np.abs((st[ok] - t).total_seconds()) / 60.0
            sel = ok[dt <= w]
        out.append(np.sort(sel))
    return out


def sigma_rrs(rrs, sigma_bin, glint, cfg):
    """S1.3 with the checkpoint-4/7 glint term:
    sigma = max(sigma_bin, sqrt(sigma_floor^2 + glint^2)),
    sigma_floor = sqrt((f_rel * Rrs)^2 + sigma_abs^2).
    Inputs: arrays of equal shape (sr-1); cfg. Outputs: (sigma, sigma_floor)."""
    floor = np.sqrt((cfg["sigma_rel"] * rrs) ** 2 + cfg["sigma_abs"] ** 2)
    g = np.nan_to_num(glint) if cfg.get("sigma_include_glint_ambiguity") else 0.0
    return np.maximum(np.nan_to_num(sigma_bin), np.sqrt(floor ** 2 + g ** 2)), floor


def bin_members(rrs_stream, glint_stream, members, cfg):
    """Median-bin each sample's member spectra.

    Inputs: rrs_stream, glint_stream (m, w) sr-1; members (list of index
    arrays); cfg. Outputs: dict of (n, w) arrays 'rrs' (median),
    'sigma_bin' ((p84 - p16)/2), 'glint' (median glint ambiguity),
    'sigma_floor', 'sigma_rrs', and (n,) 'n_in_bin'. Rows with no members
    are NaN.
    """
    n, w = len(members), rrs_stream.shape[1]
    out = {k: np.full((n, w), np.nan) for k in ("rrs", "sigma_bin", "glint")}
    out["n_in_bin"] = np.array([m.size for m in members])
    for i, m in enumerate(members):
        if m.size == 0:
            continue
        x = rrs_stream[m]
        p16, p50, p84 = np.percentile(x, [16, 50, 84], axis=0)
        out["rrs"][i], out["sigma_bin"][i] = p50, (p84 - p16) / 2.0
        out["glint"][i] = np.median(glint_stream[m], axis=0)
    out["sigma_rrs"], out["sigma_floor"] = sigma_rrs(out["rrs"], out["sigma_bin"],
                                                     out["glint"], cfg)
    return out


def file_sha256(path, chunk=1 << 20):
    """Inputs: path. Outputs: hex SHA-256 of the file (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def provenance(cfg, input_paths, hash_files=True):
    """A4.1 provenance JSON: config, input hashes, git hash, creation time.
    Inputs: cfg; input_paths (iterable); hash_files (False records sizes only,
    for quick intermediate caches). Outputs: JSON string."""
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                             capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        git = "unknown"
    hashes = {os.path.basename(p): (file_sha256(p) if hash_files else f"size:{os.path.getsize(p)}")
              for p in input_paths if os.path.exists(p)}
    return json.dumps({"config": cfg, "input_hashes": hashes, "git_hash": git,
                       "created": pd.Timestamp.now(tz="UTC").isoformat()}, default=str)


def _label_attrition(surf, day, rad, members, sst_ok):
    """Label chain for S1.6: surface -> daylight -> radiometry day -> >= 1
    QC-passed spectrum -> SST available."""
    has = np.array([m.size > 0 for m in members])
    a = day
    b = a & rad
    c = b & has
    return {"surface_samples": int(len(surf)), "daylight": int(a.sum()),
            "radiometry_day": int(b.sum()), "with_qc_spectra": int(c.sum()),
            "with_sst": int((c & sst_ok).sum())}


def build_matched(stream, jordan, cfg, rad_days=None):
    """Step P5 end to end for AMT24: labels, matchup, binning, SST, sigma.

    Inputs: stream (1-min Dataset with rrs, li, es, rho_sky, rho_sky_free,
    l_nir, l_nir_free, sst_hsas and the qc_keep flag); jordan (DataFrame from
    io.read_jordan_sst); cfg; rad_days (dates with a .sav file, optional).
    Outputs: (matched Dataset following A4.1 plus diagnostics, label
    attrition dict, per-label table DataFrame for daylight samples).
    """
    surf, _, _ = afc_surface_labels("AMT24", cfg)
    day = np.asarray(daylight_mask(surf, cfg))
    rad = np.asarray(radiometry_day_mask(surf, cfg, rad_days))
    keep = stream["qc_keep"].values.astype(bool)
    members = match_members(surf["time"].values, stream["time"].values, keep, cfg)
    members = [m if (d and r) else m[:0] for m, d, r in zip(members, day, rad)]
    st_df = pd.DataFrame({"time": stream["time"].values, "sst": stream["sst_hsas"].values})
    lo, hi = cfg["sst_valid_range"]
    st_df = st_df[(st_df["sst"] >= lo) & (st_df["sst"] <= hi)]
    hsas_at = interp_sst(surf["time"].values, st_df, cfg)
    sst = attach_sst(surf["time"].values, hsas_at, jordan, cfg)
    sst_ok = np.isfinite(sst["sst"])
    att = _label_attrition(surf, day, rad, members, sst_ok)
    use = np.array([m.size >= cfg["min_in_bin"] for m in members]) & sst_ok
    att["min_in_bin"] = int(use.sum())
    glint = glint_ambiguity(stream).values
    b = bin_members(stream["rrs"].values, glint, [members[i] for i in np.flatnonzero(use)], cfg)
    ds = _assemble_matched(surf[use].reset_index(drop=True), b, stream,
                           [members[i] for i in np.flatnonzero(use)],
                           {k: v[use] for k, v in sst.items()}, cfg)
    table = _per_label_table(surf, day & rad, stream, cfg)
    return ds, att, table


def _assemble_matched(lab, b, stream, members, sst, cfg):
    """Pack binned spectra, labels, SST and member spectra into the A4.1
    layout (plus diagnostics). Inputs from build_matched. Outputs: Dataset."""
    n, wl = len(lab), stream["wavelength"].values
    nm = max([m.size for m in members] + [1])
    mem_rrs = np.full((n, nm, wl.size), np.nan)
    mem_idx = np.full((n, nm), -1, dtype=np.int64)
    for i, m in enumerate(members):
        mem_rrs[i, :m.size] = stream["rrs"].values[m]
        mem_idx[i, :m.size] = m
    ab = lab[["pro", "syn", "peuk"]].to_numpy(float)
    cen = lab[["pro_censored", "syn_censored", "peuk_censored"]].to_numpy(bool)
    nev = lab[["pro_n_events", "syn_n_events", "peuk_n_events"]].to_numpy(float)
    dl = np.repeat(lab["dl"].to_numpy(float)[:, None], 3, axis=1)
    lw0, lw1 = (pd.Timestamp(x) for x in cfg["lange_window"])
    t = pd.DatetimeIndex(lab["time"])
    sw, sp = ("sample", "wavelength"), ("sample", "taxon")
    ds = xr.Dataset(
        {"rrs": (sw, b["rrs"], {"units": "sr-1"}),
         "sigma_rrs": (sw, b["sigma_rrs"], {"units": "sr-1"}),
         "member_rrs": (("sample", "member", "wavelength"), mem_rrs, {"units": "sr-1"}),
         "member_valid": (("sample", "member"), mem_idx >= 0, {"units": "1"}),
         "sst": (("sample",), sst["sst"], {"units": "degC"}),
         "abundance": (sp, ab, {"units": "cells mL-1"}),
         "censored": (sp, cen, {"units": "1"}),
         "dl": (sp, dl, {"units": "cells mL-1"}),
         "n_events": (sp, nev, {"units": "1"}),
         "lat": (("sample",), lab["lat"].to_numpy(float), {"units": "degrees_north"}),
         "lon": (("sample",), lab["lon"].to_numpy(float), {"units": "degrees_east"}),
         "time": (("sample",), t.values),
         "station": (("sample",), lab["station"].astype(str).to_numpy()),
         "cruise": (("sample",), np.full(n, "AMT24")),
         # diagnostics (allowed extras)
         "n_in_bin": (("sample",), b["n_in_bin"], {"units": "1"}),
         "sigma_bin": (sw, b["sigma_bin"], {"units": "sr-1"}),
         "sigma_floor": (sw, b["sigma_floor"], {"units": "sr-1"}),
         "glint_ambiguity": (sw, b["glint"], {"units": "sr-1"}),
         "member_index": (("sample", "member"), mem_idx, {"units": "1"}),
         "sst_jordan": (("sample",), sst["sst_jordan"], {"units": "degC"}),
         "sst_hsas": (("sample",), sst["sst_hsas"], {"units": "degC"}),
         "sst_diff": (("sample",), sst["sst_diff"], {"units": "degC"}),
         "sst_source": (("sample",), sst["sst_source"]),
         "in_lange_window": (("sample",), np.asarray((t.normalize() >= lw0) & (t.normalize() <= lw1))),
         "time_cast": (("sample",), pd.DatetimeIndex(lab["time_cast"]).values)},
        coords={"wavelength": ("wavelength", wl, {"units": "nm"}),
                "taxon": ["pro", "syn", "peuk"]})
    return ds


def _per_label_table(surf, eligible, stream, cfg):
    """For each daylight label on a radiometry day: 1-min spectra in the
    window after each QC rule (shows which rule costs labels)."""
    rows = []
    st = pd.DatetimeIndex(stream["time"].values)
    flags = {k: stream["qc_" + k].values.astype(bool) for k in ("time_ok", "nonneg_ok", "d2_ok", "keep")}
    for i in np.flatnonzero(eligible):
        r = surf.iloc[i]
        win = np.abs((st - r["time"]).total_seconds()) / 60.0 <= cfg["match_window_min"]
        a = win & flags["time_ok"]
        b = a & flags["nonneg_ok"]
        c = b & flags["d2_ok"]
        rows.append({"station": r["station"], "time": r["time"], "lat": r["lat"],
                     "glint_selected": int(win.sum()), "solar_time": int(a.sum()),
                     "no_negative": int(b.sum()), "second_derivative": int(c.sum()),
                     "qc_final": int((win & flags["keep"]).sum())})
    return pd.DataFrame(rows)



# --------------------------------------------------------------------------
# S1.5 transfer set (AMT23/25/28)
# --------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km, R = 6371). Inputs: degrees, broadcastable."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def match_transfer(meta, surf, cfg):
    """Pair each Brewin row with a surface FCM sample of the same cruise.

    Inputs: meta (Brewin rows of one cruise: time, lat, lon); surf (surface
    samples from select_surface_samples + add_sample_time); cfg. Outputs:
    DataFrame, one row per Brewin row: index into surf (-1 if none),
    dt_hours (sample - optics), dist_km. Candidates: |dt| <= 1.5 h and
    <= 10 km; the nearest in time wins.
    """
    st = pd.DatetimeIndex(surf["time"])
    rows = []
    for _, r in meta.iterrows():
        dt = (st - r["time"]).total_seconds().to_numpy() / 3600.0
        d = haversine_km(r["lat"], r["lon"], surf["lat"].to_numpy(), surf["lon"].to_numpy())
        ok = (np.abs(dt) <= cfg["transfer_max_dt_h"]) & (d <= cfg["transfer_max_dist_km"])
        if ok.any():
            j = np.flatnonzero(ok)[np.argmin(np.abs(dt[ok]))]
            rows.append({"surf_index": int(j), "dt_hours": float(dt[j]), "dist_km": float(d[j])})
        else:
            rows.append({"surf_index": -1, "dt_hours": np.nan, "dist_km": np.nan})
    return pd.DataFrame(rows)


def transfer_sigma(rrs, unc_pct, cfg, glint=None):
    """S1.5 with the checkpoint-8 glint term: sigma_file = |U/100 * Rrs|;
    sigma_Rrs = max(sigma_file, sqrt(sigma_floor^2 + glint^2)); sigma_floor
    (plus glint) alone where U is missing. Inputs: (n, w) arrays; cfg; glint
    ((w,) reference glint ambiguity on the same grid, or None). Outputs:
    (sigma_rrs, sigma_file, sigma_floor)."""
    floor = np.sqrt((cfg["sigma_rel"] * rrs) ** 2 + cfg["sigma_abs"] ** 2)
    g = 0.0 if (glint is None or not cfg.get("transfer_glint_term")) else np.nan_to_num(glint)
    sf = np.abs(unc_pct / 100.0 * rrs)
    return np.fmax(sf, np.sqrt(floor ** 2 + np.square(g))), sf, floor


def glint_reference(stream, cfg):
    """Median glint ambiguity per band over the QC-passed AMT24 1-min spectra
    (the checkpoint-8 transfer glint term). Inputs: 1-min Dataset with
    qc_keep and the glint-fit variables; cfg. Outputs: (wavelength (w,),
    median (w,)) on the native AMT24 grid, sr-1."""
    keep = np.flatnonzero(stream["qc_keep"].values.astype(bool))
    g = glint_ambiguity(stream.isel(time=keep)).values
    return stream["wavelength"].values, np.median(g, axis=0)


def transfer_qc(rrs, wl, cfg, resampler=None):
    """Step P3 on the Brewin spectra (S1.5): no negative Rrs in 400-700 nm and
    the second-derivative filter (the 2 nm grid is native here; the shared
    resampler onto 414-660 nm only selects bands). The solar-time rule is not
    part of S1.5. Outputs: dict 'nonneg_ok', 'd2_max', 'd2_ok', 'keep'."""
    n0, n1 = cfg["negative_check_nm"]
    vis = (wl >= n0) & (wl <= n1)
    nonneg = ~(rrs[:, vis] < 0).any(axis=1) & np.isfinite(rrs[:, vis]).all(axis=1)
    d2 = second_derivative_max(rrs, wl, cfg, resampler)
    return {"nonneg_ok": nonneg, "d2_max": d2, "d2_ok": d2 <= cfg["d2_max"],
            "keep": nonneg & (d2 <= cfg["d2_max"])}


def build_transfer(cfg, resampler=None, glint_ref=None):
    """S1.5 end to end. Inputs: cfg; resampler (default shared); glint_ref
    ((wavelength, values) from glint_reference, or None). Outputs: (Dataset
    following A4.1 plus dt_hours, dist_km, sigma_file, glint_term and QC
    columns; attrition DataFrame per cruise)."""
    meta, rrs, unc = cf_io.read_brewin(cfg)
    wl = cf_io.BREWIN_WAVELENGTH
    keep_rows, pairs, labs, att = [], [], [], []
    for cruise in cfg["transfer_cruises"]:
        m = np.flatnonzero((meta["cruise"] == cruise).to_numpy())
        usable = m[meta["usable"].to_numpy()[m]]
        surf, _ = select_surface_samples(cf_io.read_afc(afc_path(cruise, cfg), cfg), cfg)
        surf = add_sample_time(surf, cfg).reset_index(drop=True)
        pr = match_transfer(meta.iloc[usable], surf, cfg)
        matched = usable[pr["surf_index"].to_numpy() >= 0]
        pr = pr[pr["surf_index"] >= 0].reset_index(drop=True)
        qc = transfer_qc(rrs[matched], wl, cfg, resampler)
        att.append({"cruise": cruise, "brewin_rows": int(m.size), "usable": int(usable.size),
                    "matched": int(matched.size),
                    "duplicate_casts": int(pr["surf_index"].duplicated().sum()),
                    "no_negative": int(qc["nonneg_ok"].sum()),
                    "second_derivative": int(qc["keep"].sum())})
        keep_rows.append(matched[qc["keep"]])
        pairs.append(pr[qc["keep"]])
        lab = surf.iloc[pr["surf_index"][qc["keep"]].to_numpy()].reset_index(drop=True)
        lab["cruise"] = cruise
        labs.append(lab)
    idx = np.concatenate(keep_rows)
    g = None
    if glint_ref is not None:
        resample = resampler or shared_resampler()
        g = resample(np.asarray(glint_ref[1])[None], np.asarray(glint_ref[0]), wl)[0]
    ds = _assemble_transfer(meta.iloc[idx].reset_index(drop=True), rrs[idx], unc[idx],
                            pd.concat(pairs, ignore_index=True), pd.concat(labs, ignore_index=True),
                            cfg, g)
    return ds, pd.DataFrame(att)


def _assemble_transfer(meta, rrs, unc, pairs, lab, cfg, glint=None):
    """Pack the transfer set into the A4.1 layout (plus S1.5 extras)."""
    n = len(lab)
    sig, sf, floor = transfer_sigma(rrs, unc, cfg, glint)
    gt = np.zeros(rrs.shape[1]) if glint is None else np.asarray(glint)
    ab = lab[["pro", "syn", "peuk"]].to_numpy(float)
    step = np.array([cfg["dl_step"][c] for c in lab["cruise"]])
    cen = ab == 0
    sw, sp = ("sample", "wavelength"), ("sample", "taxon")
    ds = xr.Dataset(
        {"rrs": (sw, rrs, {"units": "sr-1"}),
         "sigma_rrs": (sw, sig, {"units": "sr-1"}),
         "sst": (("sample",), meta["sst"].to_numpy(float), {"units": "degC"}),
         "abundance": (sp, ab, {"units": "cells mL-1"}),
         "censored": (sp, cen, {"units": "1"}),
         "dl": (sp, np.repeat(step[:, None], 3, axis=1), {"units": "cells mL-1"}),
         "n_events": (sp, np.round(ab / step[:, None]), {"units": "1"}),
         "lat": (("sample",), lab["lat"].to_numpy(float), {"units": "degrees_north"}),
         "lon": (("sample",), lab["lon"].to_numpy(float), {"units": "degrees_east"}),
         "time": (("sample",), pd.DatetimeIndex(lab["time"]).values),
         "station": (("sample",), lab["station"].astype(str).to_numpy()),
         "cruise": (("sample",), lab["cruise"].astype(str).to_numpy()),
         # S1.5 extras
         "dt_hours": (("sample",), pairs["dt_hours"].to_numpy(float), {"units": "h"}),
         "dist_km": (("sample",), pairs["dist_km"].to_numpy(float), {"units": "km"}),
         "sigma_file": (sw, sf, {"units": "sr-1"}),
         "sigma_floor": (sw, floor, {"units": "sr-1"}),
         "glint_term": (("wavelength",), gt, {"units": "sr-1"}),
         "optics_time": (("sample",), pd.DatetimeIndex(meta["time"]).values),
         "optics_lat": (("sample",), meta["lat"].to_numpy(float), {"units": "degrees_north"}),
         "optics_lon": (("sample",), meta["lon"].to_numpy(float), {"units": "degrees_east"}),
         "sst_source": (("sample",), np.where(meta["sst_method"].to_numpy() == 2,
                                              "brewin_underway", "brewin_profiler")),
         **{k: (("sample",), meta[k].to_numpy(float)) for k in cf_io.BREWIN_QC}},
        coords={"wavelength": ("wavelength", cf_io.BREWIN_WAVELENGTH, {"units": "nm"}),
                "taxon": ["pro", "syn", "peuk"]})
    return ds



# --------------------------------------------------------------------------
# Step 9: one end-to-end run from the raw inputs, written to DERIVED_ROOT
# --------------------------------------------------------------------------

def derived_root(cfg):
    """Inputs: cfg. Outputs: <AMT_ROOT>/AMT24/derived/claude_fun (A4)."""
    return os.path.join(cfg["AMT_ROOT"], "AMT24", "derived", "claude_fun")


def write_dataset(ds, path, prov, contract=True):
    """Write a dataset with provenance and compression, read it back and (if
    a spectra-label set) run check_contract on the read-back copy.
    Inputs: Dataset, output path, provenance JSON, contract flag. Outputs:
    the read-back Dataset (loaded)."""
    ds = ds.copy()
    ds.attrs["provenance"] = prov
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars
           if ds[v].dtype.kind in "fiub"}
    ds.to_netcdf(path, encoding=enc)
    with xr.open_dataset(path) as back:
        back = back.load()
    if contract:
        check_contract(back)
    return back


def run_p1_to_p3(cfg, files=None):
    """Steps P1-P3 over every non-excluded day. Inputs: cfg; files (dict date
    -> .sav path, default all). Outputs: (1-min Dataset with qc_* flags,
    spectra attrition dict raw -> ... -> QC)."""
    files = files or cf_io.list_hsas_files(cfg)
    parts, att = [], {}
    for day in files:
        if day.day_of_year in cfg["exclude_radiometry_doy"]:
            continue
        one, a = process_day_p1_p2(cf_io.read_hsas_day(day, cfg), cfg)
        parts.append(one)
        for k, v in a.items():
            att[k] = att.get(k, 0) + v
    stream = xr.concat(parts, dim="time")
    qc = spectral_qc(stream, cfg)
    for k, v in qc.items():
        stream["qc_" + k] = ("time", v)
    qa = qc_attrition(qc)
    qa.pop("glint_selected")
    return stream, {**att, **qa}


def stage1_inputs(cfg):
    """All raw input paths (for provenance hashes): the .sav files, the four
    AFC files, the Jordan netCDF and the Brewin CSV."""
    paths = list(cf_io.list_hsas_files(cfg).values())
    paths += [afc_path(c, cfg) for c in cfg["afc_files"]]
    paths += [os.path.join(cfg["AMT_ROOT"], cfg["jordan_file"]),
              os.path.join(cfg["AMT_ROOT"], cfg["brewin_file"])]
    return paths


def summarise(ds, name):
    """One summary row for a spectra-label dataset."""
    cen = ds["censored"].sum("sample").values
    src = pd.Series(ds["sst_source"].values).value_counts().to_dict() if "sst_source" in ds else {}
    return {"dataset": name, "samples": int(ds.sizes["sample"]),
            "bands": int(ds.sizes["wavelength"]),
            "wavelength_nm": f"{ds['wavelength'].values[0]:g}-{ds['wavelength'].values[-1]:g}",
            "censored_pro": int(cen[0]), "censored_syn": int(cen[1]), "censored_peuk": int(cen[2]),
            "missing_labels": int(np.isnan(ds["abundance"].values).sum()),
            "sst_sources": "; ".join(f"{k} {v}" for k, v in src.items()),
            "cruises": "; ".join(f"{k} {v}" for k, v in
                                 pd.Series(ds["cruise"].values).value_counts().sort_index().items())}


def run_stage1(cfg, hash_files=True):
    """Stage 1 end to end from the raw inputs; writes the A4.1 files.

    Inputs: cfg; hash_files (SHA-256 of every input for provenance).
    Outputs: summary DataFrame of the two spectra-label datasets. Writes to
    DERIVED_ROOT: amt24_matched.nc, transfer_amt23_25_28.nc,
    amt24_rrs_1min.nc, attrition_amt24.csv, attrition_transfer.csv.
    """
    root = derived_root(cfg)
    os.makedirs(root, exist_ok=True)
    files = cf_io.list_hsas_files(cfg)
    rad_days = [d for d in files if d.day_of_year not in cfg["exclude_radiometry_doy"]]
    stream, spec_att = run_p1_to_p3(cfg, files)
    jordan = cf_io.read_jordan_sst(cfg)
    matched, lab_att, _ = build_matched(stream, jordan, cfg, rad_days)
    transfer, tr_att = build_transfer(cfg, glint_ref=glint_reference(stream, cfg))
    prov = provenance(cfg, stage1_inputs(cfg), hash_files)
    write_dataset(matched, os.path.join(root, "amt24_matched.nc"), prov)
    write_dataset(transfer, os.path.join(root, "transfer_amt23_25_28.nc"), prov)
    write_dataset(stream, os.path.join(root, "amt24_rrs_1min.nc"), prov, contract=False)
    att = [{"chain": "spectra", "step": k, "count": v} for k, v in spec_att.items()]
    att += [{"chain": "labels", "step": k, "count": v} for k, v in lab_att.items()]
    pd.DataFrame(att).to_csv(os.path.join(root, "attrition_amt24.csv"), index=False)
    tr_att.to_csv(os.path.join(root, "attrition_transfer.csv"), index=False)
    return pd.DataFrame([summarise(matched, "amt24_matched"),
                         summarise(transfer, "transfer_amt23_25_28")])
