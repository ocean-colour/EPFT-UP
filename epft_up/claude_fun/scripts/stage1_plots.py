"""Stage 1 verification plots (cf_design.md, S1.8).

Usage:  python -m epft_up.claude_fun.scripts.stage1_plots --step 1
        python -m epft_up.claude_fun.scripts.stage1_plots --step 2 [--doy 280]
        python -m epft_up.claude_fun.scripts.stage1_plots --step 3
        python -m epft_up.claude_fun.scripts.stage1_plots --step 4
        python -m epft_up.claude_fun.scripts.stage1_plots --diag-lnir     (after --step 4)
        python -m epft_up.claude_fun.scripts.stage1_plots --step 5        (after --step 4)
        python -m epft_up.claude_fun.scripts.stage1_plots --step 6        (after --step 4)
        python -m epft_up.claude_fun.scripts.stage1_plots --step 7        (after --step 5)
        python -m epft_up.claude_fun.scripts.stage1_plots --step 8
        python -m epft_up.claude_fun.scripts.stage1_plots --step 9        (end-to-end from raw inputs)
        python -m epft_up.claude_fun.scripts.stage1_plots --quicklook [--n 9 --seed 0]
Needs $OS_COLOR. Figures go to <DERIVED_ROOT>/reports/stage1/.
"""
import argparse
import copy
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from epft_up.claude_fun import io as cf_io  # noqa: E402
from epft_up.claude_fun import pipeline as cf_pipe  # noqa: E402
from epft_up.claude_fun.contract import check_contract  # noqa: E402

CRUISES = ("AMT23", "AMT24", "AMT25", "AMT28")
TAXA = (("pro", "Prochlorococcus"), ("syn", "Synechococcus"), ("peuk", "Picoeukaryotes"))


def report_dir(cfg):
    """Inputs: cfg. Outputs: path of <DERIVED_ROOT>/reports/stage1 (created)."""
    d = os.path.join(cfg["AMT_ROOT"], "AMT24", "derived", "claude_fun", "reports", "stage1")
    os.makedirs(d, exist_ok=True)
    return d


def _fingerprint_panel(ax, values, fit, step_cfg, cruise, cfg):
    """One cruise: histogram of reported values < 20 with round(k*step) marks."""
    v = values[np.isfinite(values) & (values > 0) & (values < 20)]
    if fit["method"] == "rounding":
        ax.bar(np.arange(1, 20), np.bincount(v.astype(int), minlength=20)[1:20],
               width=0.8, color="0.6", label="reported values")
    else:
        ax.hist(v, bins=np.arange(0, 20.05, 0.05), color="0.4", label="reported values")
    if fit["method"] == "rounding":   # line width = number of k rounding to v
        f = cfg["dl_fit"]
        c = cf_io._counts_per_value(step_cfg, 20, f["rel_jitter"], f["n_jitter"])
        for v_, n in zip(range(1, 20), c):
            if n > 0.05:
                ax.axvline(v_, color="C3", lw=0.8 * n, ls="--")
    else:
        for m in np.arange(1, 20 / step_cfg) * step_cfg:
            ax.axvline(m, color="C3", lw=0.8, ls="--")
    p = fit.get("null_p", np.nan)
    ax.set_title(f"{cruise}: fit step {fit['step']:.3f} (range {fit['step_range'][0]:.2f}-"
                 f"{fit['step_range'][1]:.2f}), config {step_cfg}; "
                 f"gain {fit.get('dloglik_vs_1', np.nan):.1f}, p {p:.3f}", fontsize=8)
    ax.set_xlabel("reported abundance (cells mL$^{-1}$)")
    ax.set_ylabel("number of values")
    ax.set_xticks(range(0, 21))


def plot_dl_fingerprint(cfg, out):
    """Inputs: cfg, output dir. Outputs: dict cruise -> fit; writes PNG."""
    fig, axes = plt.subplots(len(CRUISES), 1, figsize=(9, 2.6 * len(CRUISES)))
    fits = {}
    for ax, c in zip(axes, CRUISES):
        df = cf_io.read_afc(cf_pipe.afc_path(c, cfg), cfg)
        vals = df[["pro", "syn", "peuk"]].to_numpy(float).ravel()
        fits[c] = cf_io.fit_quantisation_step(vals, cfg)
        _fingerprint_panel(ax, vals, fits[c], cfg["dl_step"][c], c, cfg)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step1_dl_fingerprint.png"), dpi=130)
    plt.close(fig)
    return fits


def _labels_panel(ax, surf, taxon, name, day):
    """One taxon: log10 abundance vs latitude; censored at DL as down-triangles."""
    cen = surf[taxon + "_censored"].to_numpy()
    y = np.log10(np.where(cen, surf["dl"], surf[taxon]))
    for sel, mk, lab in ((day & ~cen, "o", "daylight"), (~day & ~cen, "o", "night"),
                         (cen, "v", "censored (at DL)")):
        face = "C0" if lab == "daylight" else ("none" if lab == "night" else "C3")
        ax.scatter(surf["lat"][sel], y[sel], marker=mk, facecolors=face,
                   edgecolors="C3" if lab.startswith("cen") else "C0", s=22, label=lab)
    ax.set_ylabel(f"log10 {name}\n(cells mL$^{{-1}}$)")


def plot_labels_vs_lat(cfg, out, cruise):
    """Inputs: cfg, output dir, cruise. Outputs: (surface df, attrition); PNG."""
    surf, att, _ = cf_pipe.afc_surface_labels(cruise, cfg)
    day = np.asarray(cf_pipe.daylight_mask(surf, cfg))
    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for ax, (t, name) in zip(axes, TAXA):
        _labels_panel(ax, surf, t, name, day)
    axes[0].legend(fontsize=7)
    axes[0].set_title(f"{cruise} surface samples (≤{cfg['max_depth_m']:g} m), n = {len(surf)}")
    axes[-1].set_xlabel("latitude (°N)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"s1_step1_labels_vs_lat_{cruise}.png"), dpi=130)
    plt.close(fig)
    return surf, att


def _amt24_counts(surf, cfg):
    """Daylight / radiometry-day counts that S1.9 asks to reproduce."""
    day = np.asarray(cf_pipe.daylight_mask(surf, cfg))
    rad = np.asarray(cf_pipe.radiometry_day_mask(surf, cfg))
    return {"surface": len(surf), "daylight": int(day.sum()),
            "daylight_on_radiometry_days": int((day & rad).sum()),
            "daylight_pro_censored": int(surf.loc[day, "pro_censored"].sum())}


def step1(cfg):
    """Checkpoint 1: DL fingerprint and labels-vs-latitude plots + numbers."""
    out = report_dir(cfg)
    fits = plot_dl_fingerprint(cfg, out)
    summary = {"dl_fit": fits, "attrition": {}}
    for c in CRUISES:
        surf, att = plot_labels_vs_lat(cfg, out, c)
        summary["attrition"][c] = att
        if c == "AMT24":
            summary["amt24_counts"] = _amt24_counts(surf, cfg)
    with open(os.path.join(out, "s1_step1_numbers.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


def _window_spectra(day_ds, t, half_min):
    """Provider Rrs spectra within +-half_min of time t.
    Inputs: tidy HSAS Dataset (or None), sample time, half-window in minutes.
    Outputs: (Rrs array (n, wavelength), HSAS SST array (n,))."""
    if day_ds is None:
        return np.empty((0, 141)), np.empty(0)
    dt = pd.Timedelta(minutes=half_min)
    sel = day_ds.sel(time=slice(t - dt, t + dt))
    return sel["rrs_provider"].values, sel["sst_hsas"].values


def _label_text(row):
    """Inputs: one surface-sample row. Outputs: multi-line annotation."""
    lines = []
    for t, name in (("pro", "Pro"), ("syn", "Syn"), ("peuk", "Peuk")):
        val = f"<{row['dl']:.2f}" if row[t + "_censored"] else f"{row[t]:.3g}"
        lines.append(f"{name} {val} mL$^{{-1}}$")
    return "\n".join(lines)


def _quicklook_panel(ax, row, rrs, sst, wl):
    """One FCM sample: median provider Rrs, 16-84 % band, counts, SST."""
    if len(rrs) == 0:
        ax.text(0.5, 0.5, "no spectra in window", ha="center", transform=ax.transAxes)
    else:
        p16, p50, p84 = np.nanpercentile(rrs, [16, 50, 84], axis=0)
        ax.fill_between(wl, p16, p84, color="C0", alpha=0.3, lw=0)
        ax.plot(wl, p50, color="C0", lw=1.2)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlim(350, 750)
    st = cf_pipe.solar_time_hours([row["time"]], [row["lon"]])[0]
    ax.set_title(f"{row['station']}  {row['time']:%d %b %H:%M} UTC  {row['lat']:.1f}°N\n"
                 f"solar {st:.1f} h, n = {len(rrs)}, "
                 f"SST$_{{HSAS}}$ {np.nanmedian(sst) if len(sst) else np.nan:.1f} °C", fontsize=8)
    ax.text(0.97, 0.95, _label_text(row), transform=ax.transAxes, ha="right",
            va="top", fontsize=7, bbox={"fc": "white", "ec": "0.7", "alpha": 0.8})


def quicklook_spectra(cfg, n, seed):
    """Quick look, not a pipeline product: provider Rrs (fixed rho = 0.028, no
    screening, no glint selection) within +-15 min of randomly chosen AMT24
    daylight surface FCM samples, with their counts and the HSAS SST column.
    Inputs: cfg, number of samples, random seed. Outputs: writes one PNG."""
    surf, _, _ = cf_pipe.afc_surface_labels("AMT24", cfg)
    ok = np.asarray(cf_pipe.daylight_mask(surf, cfg) & cf_pipe.radiometry_day_mask(surf, cfg))
    pick = surf[ok].sample(n=min(n, ok.sum()), random_state=seed).sort_values("lat")
    days = {}
    ncol = 3
    fig, axes = plt.subplots(-(-len(pick) // ncol), ncol, figsize=(12, 3.2 * -(-len(pick) // ncol)),
                             sharex=True, squeeze=False)
    for ax, (_, row) in zip(axes.ravel(), pick.iterrows()):
        d = row["time"].normalize()
        if d not in days:
            days[d] = cf_io.read_hsas_day(d, cfg)
        rrs, sst = _window_spectra(days[d], row["time"], 15)
        _quicklook_panel(ax, row, rrs, sst, cf_io.HSAS_WAVELENGTH)
    for ax in axes.ravel()[len(pick):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("provider R$_{rs}$ (sr$^{-1}$)")
    for ax in axes[-1]:
        ax.set_xlabel("wavelength (nm)")
    fig.suptitle("Quick look: provider R$_{rs}$ (unscreened, fixed ρ), median and 16–84 % "
                 "within ±15 min of the FCM sample time", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(report_dir(cfg), f"s1_quicklook_spectra_seed{seed}.png"), dpi=130)
    plt.close(fig)


def plot_daily_coverage(inv, cfg, out):
    """Spectra per day (top) and UTC span of each day's spectra (bottom).
    Inputs: inventory from io.hsas_inventory, cfg, output dir. Outputs: PNG."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    have = inv[inv["present"]]
    a1.bar(have["doy"], have["n_spectra"], color="C0", width=0.8)
    for doy in inv.loc[~inv["present"], "doy"]:
        a1.axvspan(doy - 0.4, doy + 0.4, color="C3", alpha=0.3)
        a1.text(doy, a1.get_ylim()[1] * 0.02, f"{doy}\nno file", ha="center",
                fontsize=7, color="C3")
    a1.set_ylabel("spectra per day")
    a1.set_title(f"AMT24 HyperSAS Level-2: {int(inv['present'].sum())} files, "
                 f"{int(inv['n_spectra'].sum()):,} spectra "
                 f"(design: 37, {cfg['amt24_n_spectra']:,})", fontsize=9)
    h0 = have["t_first"].dt.hour + have["t_first"].dt.minute / 60
    h1 = have["t_last"].dt.hour + have["t_last"].dt.minute / 60
    a2.vlines(have["doy"], h0, h1, color="C0", lw=4)
    a2.set_ylabel("UTC hour of first–last spectrum")
    a2.set_ylim(0, 24)
    a2.set_xlabel("day of year 2014")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step2_daily_coverage.png"), dpi=130)
    plt.close(fig)


def plot_raw_example(cfg, out, doy):
    """Lt, Li and Es of the spectrum nearest the day's minimum solar zenith.
    Inputs: cfg, output dir, day of year (2014). Outputs: PNG."""
    day = pd.Timestamp("2014-01-01") + pd.Timedelta(days=doy - 1)
    ds = cf_io.read_hsas_day(day, cfg)
    i = int(np.nanargmin(ds["solar_zenith"].values))
    sp = ds.isel(time=i)
    fig, ax = plt.subplots(figsize=(8, 5))
    for v, lab in (("es", "E$_s$"), ("li", "L$_i$ (sky)"), ("lt", "L$_t$ (total)")):
        ax.plot(sp["wavelength"], sp[v], label=lab)
    nonpos = {v: int((sp[v] <= 0).sum()) for v in ("es", "li", "lt")}
    ax.set_yscale("log")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("E$_s$ (µW cm$^{-2}$ nm$^{-1}$), L (µW cm$^{-2}$ nm$^{-1}$ sr$^{-1}$)")
    ax.set_title(f"{pd.Timestamp(sp['time'].values):%Y-%m-%d %H:%M:%S} UTC, "
                 f"{float(sp['lat']):.2f}°N {float(sp['lon']):.2f}°E, "
                 f"θ$_0$ {float(sp['solar_zenith']):.1f}°, pitch {float(sp['pitch']):.1f}°, "
                 f"roll {float(sp['roll']):.1f}°\nnon-positive bands: {nonpos}", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"s1_step2_raw_example_doy{doy}.png"), dpi=130)
    plt.close(fig)


def step2(cfg, doy):
    """Checkpoint 2: daily coverage and one raw Lt/Li/Es example."""
    out = report_dir(cfg)
    inv = cf_io.hsas_inventory(cfg)
    inv.to_csv(os.path.join(out, "s1_step2_inventory.csv"), index=False)
    plot_daily_coverage(inv, cfg, out)
    plot_raw_example(cfg, out, doy)
    print(inv.to_string(index=False))
    print("unit checks (median over days): Li/Es(550) "
          f"{inv['li_over_es_550'].median():.3f} sr-1 (overcast 0.32), "
          f"PAR/int(Es) {inv['par_over_int_es'].median():.3f} (0.046 if Es in uW cm-2 nm-1)")
    print(f"files {int(inv['present'].sum())}, spectra {int(inv['n_spectra'].sum())}, "
          f"missing DOY {inv.loc[~inv['present'], 'doy'].tolist()}")


def _clear_days(cfg, out, n=4):
    """The n days with the lowest Li/Es(550) in the Step 2 inventory (clear
    skies), skipping excluded days. Inputs: cfg, report dir, n. Outputs: list
    of dates."""
    path = os.path.join(out, "s1_step2_inventory.csv")
    inv = pd.read_csv(path, parse_dates=["date"]) if os.path.exists(path) else cf_io.hsas_inventory(cfg)
    inv = inv[inv["present"] & ~inv["doy"].isin(cfg["exclude_radiometry_doy"])]
    return list(inv.nsmallest(n, "li_over_es_550")["date"])


def _collect_geometry(cfg):
    """Run Step P1 on every day. Outputs: (per-day DataFrame of attrition and
    convention results, dict of concatenated per-spectrum arrays)."""
    rows, acc = [], {k: [] for k in ("tilt", "zen", "adphi", "dphi", "nir_ratio", "pre_dphi")}
    for day in cf_io.list_hsas_files(cfg):
        ds = cf_io.read_hsas_day(day, cfg)
        conv = cf_pipe.dphi_convention(ds, cfg)
        sc = cf_pipe.geometry_screen(ds, cfg)
        excluded = day.day_of_year in cfg["exclude_radiometry_doy"]
        rows.append({"date": day, "doy": day.day_of_year, "excluded": excluded,
                     **cf_pipe.geometry_attrition(sc), **conv})
        if excluded:
            continue
        nir = ds.sel(wavelength=slice(750, 800))
        ratio = (nir["lt"].mean("wavelength") / nir["li"].mean("wavelength")).values
        pre = sc["tilt_ok"] & sc["zenith_ok"]
        for k, v in (("tilt", sc["tilt"]), ("zen", ds["solar_zenith"].values),
                     ("adphi", sc["abs_dphi"]), ("dphi", wrap(ds["delta_azimuth"].values))):
            acc[k].append(v)
        acc["nir_ratio"].append(ratio[pre])
        acc["pre_dphi"].append(wrap(ds["delta_azimuth"].values)[pre])
    return pd.DataFrame(rows), {k: np.concatenate(v) for k, v in acc.items()}


def wrap(a):
    """Shorthand for pipeline.wrap180."""
    return cf_pipe.wrap180(a)


def plot_geometry_histograms(arr, cfg, out):
    """Histograms of tilt, solar zenith and |Delta-phi| with the P1 thresholds."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    specs = ((arr["tilt"], np.arange(0, 15.25, 0.25), [cfg["tilt_max_deg"]], "tilt (°)"),
             (arr["zen"], np.arange(0, 91, 1), cfg["zenith_range_deg"], "solar zenith θ$_0$ (°)"),
             (arr["adphi"], np.arange(0, 181, 2), cfg["dphi_range_deg"], "|Δϕ| (°)"))
    for ax, (x, bins, thr, lab) in zip(axes, specs):
        ax.hist(np.clip(x, bins[0], bins[-1]), bins=bins, color="0.55")
        for t in thr:
            ax.axvline(t, color="C3", lw=1.2)
        lo, hi = (0.0, thr[0]) if len(thr) == 1 else thr
        frac = np.mean((x > lo) & (x < hi)) if len(thr) == 2 else np.mean(x < thr[0])
        ax.set_title(f"kept by this screen alone: {100 * frac:.1f} %", fontsize=9)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("spectra")
    fig.suptitle(f"Step P1 geometry, {arr['tilt'].size:,} spectra "
                 f"(excluding DOY {list(cfg['exclude_radiometry_doy'])})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step3_geometry_histograms.png"), dpi=130)
    plt.close(fig)


def plot_dphi_convention(cfg, out, days, per_day):
    """File Delta-phi against (sensor azimuth - solar azimuth) on clear days."""
    fig, axes = plt.subplots(1, len(days), figsize=(3.6 * len(days), 3.8), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, day in zip(axes[0], days):
        ds = cf_io.read_hsas_day(day, cfg)
        i = rng.choice(ds.sizes["time"], min(3000, ds.sizes["time"]), replace=False)
        comp = wrap(ds["ship_orientation"].values[i] - ds["azimuth"].values[i])
        ax.scatter(comp, ds["delta_azimuth"].values[i], s=2, alpha=0.4)
        g = np.array([-180, 180])
        ax.plot(g, g, "C2-", lw=0.8, label="1:1 (sensor − sun)")
        ax.plot(g, -g, "C3--", lw=0.8, label="sign-flipped")
        r = per_day.set_index("date").loc[day]
        ax.set_title(f"DOY {day.day_of_year}: MAD {r['mad_same_deg']:.1e}° / "
                     f"{r['mad_flipped_deg']:.0f}°\n{r['verdict']}", fontsize=8)
        ax.set_xlabel("ship orientation − solar azimuth (°)")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-180, 180)
    axes[0, 0].set_ylabel("file Δ-azimuth (°)")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step3_dphi_convention.png"), dpi=130)
    plt.close(fig)


def plot_glint_vs_dphi(arr, cfg, out):
    """Extra check: NIR Lt/Li against signed file Delta-phi (tilt and zenith
    screens applied). Sun glint should peak near 0 (looking towards the sun)
    if the file angle is the true sensor-sun relative azimuth."""
    edges = np.arange(-180, 181, 5)
    mid = edges[:-1] + 2.5
    idx = np.digitize(arr["pre_dphi"], edges) - 1
    n = np.bincount(idx, minlength=mid.size)[:mid.size]
    q = np.full((mid.size, 2), np.nan)
    for j in np.where(n >= 200)[0]:
        q[j] = np.percentile(arr["nir_ratio"][idx == j], [10, 50])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(mid, q[:, 1], "C0-o", ms=3, label="median")
    ax.plot(mid, q[:, 0], "C1-o", ms=3, label="10th percentile")
    d0, d1 = cfg["dphi_range_deg"]
    for sgn in (-1, 1):
        ax.axvspan(sgn * d0, sgn * d1, color="C2", alpha=0.1)
    ax.set_yscale("log")
    ax.set_xlabel("file Δ-azimuth (°)  [green: kept by |Δϕ| screen]")
    ax.set_ylabel("L$_t$/L$_i$, mean over 750–800 nm")
    ax.set_title("Glint against relative azimuth (tilt and θ$_0$ screens applied; bins with ≥ 200 spectra)",
                 fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step3_glint_vs_dphi.png"), dpi=130)
    plt.close(fig)


def step3(cfg):
    """Checkpoint 3: Step P1 histograms, Delta-phi convention, attrition."""
    out = report_dir(cfg)
    per_day, arr = _collect_geometry(cfg)
    per_day.to_csv(os.path.join(out, "s1_step3_geometry_by_day.csv"), index=False)
    plot_geometry_histograms(arr, cfg, out)
    plot_dphi_convention(cfg, out, _clear_days(cfg, out), per_day)
    plot_glint_vs_dphi(arr, cfg, out)
    used = per_day[~per_day["excluded"]]
    print(per_day.to_string(index=False))
    print("attrition (excluded days left out):",
          {k: int(used[k].sum()) for k in ("raw", "tilt", "geometry")})
    print("convention verdicts:", per_day["verdict"].value_counts().to_dict())


def cache_dir(cfg):
    """Inputs: cfg. Outputs: <DERIVED_ROOT>/cache (created). Intermediate
    files only; the A4.1 deliverables are written at Step 9."""
    d = os.path.join(cfg["AMT_ROOT"], "AMT24", "derived", "claude_fun", "cache")
    os.makedirs(d, exist_ok=True)
    return d


def run_p1_p2(cfg):
    """Steps P1-P2 on every non-excluded day. Outputs: (1-min Dataset,
    per-day attrition DataFrame); also caches the Dataset to netCDF."""
    parts, rows = [], []
    for day in cf_io.list_hsas_files(cfg):
        if day.day_of_year in cfg["exclude_radiometry_doy"]:
            continue
        one, att = cf_pipe.process_day_p1_p2(cf_io.read_hsas_day(day, cfg), cfg)
        parts.append(one)
        rows.append({"date": day, "doy": day.day_of_year, **att})
    ds = xr.concat(parts, dim="time")
    ds.to_netcdf(os.path.join(cache_dir(cfg), "amt24_1min_p1_p2.nc"))
    return ds, pd.DataFrame(rows)


def plot_rho_lnir(ds, cfg, out):
    """Histograms of the fitted rho_sky and L_NIR/Es (sr-1), bound pile-ups noted."""
    lo, hi = cfg["rho_sky_bounds"]
    rho = ds["rho_sky"].values
    e775 = ds["es"].sel(wavelength=775.0, method="nearest").values
    lnir = ds["l_nir"].values / e775
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.hist(rho, bins=np.linspace(lo, hi, 51), color="0.55")
    for b in (lo, hi):
        a1.axvline(b, color="C3")
    a1.set_title(f"ρ_sky: at 0 {100 * np.mean(rho <= lo + 1e-9):.1f} %, at {hi} "
                 f"{100 * np.mean(rho >= hi - 1e-9):.1f} %, median {np.median(rho):.4f}", fontsize=9)
    a1.set_xlabel("ρ_sky")
    a1.set_ylabel("1-min spectra")
    top = np.percentile(lnir, 99)
    a2.hist(np.clip(lnir, 0, top), bins=50, color="0.55")
    a2.axvline(0, color="C3")
    a2.set_title(f"L_NIR/E_s(775): at 0 {100 * np.mean(lnir <= 0):.1f} %, "
                 f"median {np.median(lnir):.2e} sr$^{{-1}}$ (clipped at 99th pct)", fontsize=9)
    a2.set_xlabel("L_NIR / E_s(775 nm) (sr$^{-1}$)")
    fig.suptitle(f"Step P2 glint fit, {rho.size:,} 1-min spectra", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step4_rho_lnir_hist.png"), dpi=130)
    plt.close(fig)


def plot_before_after(ds, cfg, out, n=6, seed=0):
    """Example 1-min spectra: uncorrected Lt/Es (before), provider Rrs, our
    Rrs (after). After: near zero over the NIR window, positive in the blue."""
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(ds.sizes["time"], n, replace=False))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    wl = ds["wavelength"].values
    lo, hi = cfg["nir_window_nm"]
    for ax, i in zip(axes.ravel(), pick):
        sp = ds.isel(time=i)
        ax.plot(wl, sp["lt"] / sp["es"], color="C3", lw=1, ls=":", label="before: L$_t$/E$_s$")
        ax.plot(wl, sp["rrs_provider"], color="0.5", lw=1, label="provider (ρ = 0.028)")
        ax.plot(wl, sp["rrs"], color="C0", lw=1.4, label="ours (L1 fit)")
        ax.axvspan(lo, hi, color="C1", alpha=0.12)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlim(350, 800)
        ax.set_title(f"{pd.Timestamp(sp['time'].values):%d %b %H:%M} UTC, {float(sp['lat']):.1f}°N\n"
                     f"ρ_sky {float(sp['rho_sky']):.4f}, L_NIR {float(sp['l_nir']):.3f}", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("R$_{rs}$ (sr$^{-1}$)")
    for ax in axes[-1]:
        ax.set_xlabel("wavelength (nm)  [orange: NIR fit window]")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step4_before_after.png"), dpi=130)
    plt.close(fig)


def plot_provider_minus_ours(ds, out, n_lines=25, seed=0):
    """Provider minus our Rrs against wavelength: median, 16-84 %, examples."""
    d = (ds["rrs_provider"] - ds["rrs"]).values
    wl = ds["wavelength"].values
    p16, p50, p84 = np.nanpercentile(d, [16, 50, 84], axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    rng = np.random.default_rng(seed)
    for i in rng.choice(d.shape[0], n_lines, replace=False):
        ax.plot(wl, d[i], color="0.75", lw=0.6)
    ax.fill_between(wl, p16, p84, color="C0", alpha=0.3, lw=0, label="16–84 %")
    ax.plot(wl, p50, color="C0", lw=1.5, label="median")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("provider − ours R$_{rs}$ (sr$^{-1}$)")
    ax.set_title(f"{d.shape[0]:,} 1-min spectra; grey: {n_lines} random examples. "
                 "Expected = ((0.028 − ρ)L$_i$ − L_NIR)/E$_s$, smooth in λ", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step4_provider_minus_ours.png"), dpi=130)
    plt.close(fig)


def step4(cfg):
    """Checkpoint 4: rho/L_NIR histograms, before/after, provider - ours."""
    out = report_dir(cfg)
    ds, att = run_p1_p2(cfg)
    att.to_csv(os.path.join(out, "s1_step4_attrition_by_day.csv"), index=False)
    plot_rho_lnir(ds, cfg, out)
    plot_before_after(ds, cfg, out)
    plot_provider_minus_ours(ds, out)
    print("attrition:", {k: int(att[k].sum()) for k in ("raw", "tilt", "geometry", "glint_selected")})
    q = ds["rrs"].sel(wavelength=[443.0, 555.0, 775.0], method="nearest")
    print("our Rrs median at 443/555/775 nm:", np.round(np.nanmedian(q.values, axis=0), 5))
    print("rho_sky percentiles 5/50/95:", np.round(np.percentile(ds["rho_sky"], [5, 50, 95]), 4))
    print("rho_sky with L_NIR unbounded, 5/50/95:",
          np.round(np.percentile(ds["rho_sky_free"], [5, 50, 95]), 4))
    print("rho_sky at upper bound:", int(ds["rho_at_upper_bound"].sum()))


def diag_lnir(cfg):
    """Diagnostic for the L_NIR = 0 pile-up (checkpoint 4), from the cache.

    Refits the cached 1-min spectra with L_NIR allowed to go negative and
    shows (a) where the unbounded L_NIR lands and (b) how much the bound
    changes Rrs at 443/555/665 nm, against sigma_abs = 8.2e-5 sr-1. Also
    lists where the rho_sky = 0.1 pile-up comes from.
    """
    out = report_dir(cfg)
    ds = xr.open_dataset(os.path.join(cache_dir(cfg), "amt24_1min_p1_p2.nc"))
    m = cf_pipe.nir_band_mask(ds["wavelength"].values, cfg)
    free = cf_pipe.l1_glint_fit(ds["lt"].values[:, m], ds["li"].values[:, m], cfg,
                                lnir_bounded=False)
    es = ds["es"].values
    e775 = ds["es"].sel(wavelength=775.0, method="nearest").values
    at0 = ds["l_nir"].values <= 0
    d_lnir = free["l_nir"] / e775
    bands = [443.0, 555.0, 665.0]
    j = [int(np.argmin(np.abs(ds["wavelength"].values - b))) for b in bands]
    li = ds["li"].values[:, j]
    rrs_free = (ds["lt"].values[:, j] - free["rho_sky"][:, None] * li
                - free["l_nir"][:, None]) / es[:, j]
    delta = ds["rrs"].values[:, j] - rrs_free
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    x = d_lnir[at0]
    a1.hist(np.clip(x, *np.percentile(x, [1, 99])), bins=60, color="0.55")
    a1.axvline(0, color="C3")
    a1.set_title(f"unbounded L_NIR/E_s for the {at0.sum():,} spectra at the bound; "
                 f"median {np.median(x):.1e}", fontsize=8)
    a1.set_xlabel("unbounded L_NIR / E_s(775) (sr$^{-1}$)")
    for k, b in enumerate(bands):
        y = delta[at0, k]
        a2.hist(np.clip(y, *np.percentile(y, [1, 99])), bins=60, histtype="step", lw=1.3,
                label=f"{b:.0f} nm: median {np.median(y):.1e}")
    for v in (-8.2e-5, 8.2e-5):
        a2.axvline(v, color="k", ls="--", lw=0.8)
    a2.set_xlabel("R$_{rs}$ bounded − unbounded (sr$^{-1}$)  [dashed: ±σ_abs]")
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step4_diag_lnir_bound.png"), dpi=130)
    plt.close(fig)
    up = ds["rho_sky"].values >= cfg["rho_sky_bounds"][1] - 1e-9
    t = pd.DatetimeIndex(ds["time"].values)
    print(f"L_NIR at bound: {at0.mean():.1%}; unbounded L_NIR < 0 for "
          f"{np.mean(free['l_nir'][at0] < 0):.1%} of them")
    for k, b in enumerate(bands):
        print(f"  Rrs({b:.0f}) bounded - unbounded: median {np.median(delta[at0, k]):.2e}, "
              f"95th pct |.| {np.percentile(np.abs(delta[at0, k]), 95):.2e} sr-1")
    print(f"rho_sky at 0.1: {up.sum()} spectra; by day of year:",
          pd.Series(t[up].day_of_year).value_counts().sort_index().to_dict())
    if not up.any():
        return
    print("  their median solar zenith / |dphi| / wind:",
          round(float(np.median(ds["solar_zenith"].values[up])), 1),
          round(float(np.median(np.abs(ds["delta_azimuth"].values[up]))), 1),
          round(float(np.nanmedian(ds["wind_speed"].values[up])), 1),
          "| all spectra:", round(float(np.median(ds["solar_zenith"].values)), 1),
          round(float(np.median(np.abs(ds["delta_azimuth"].values))), 1),
          round(float(np.nanmedian(ds["wind_speed"].values)), 1))


def _qc_example(ds, qc, mask, seed):
    """Index of one random spectrum satisfying mask (or None)."""
    idx = np.flatnonzero(mask)
    return int(np.random.default_rng(seed).choice(idx)) if idx.size else None


def plot_d2_distribution(qc, cfg, out):
    """Max |d2Rrs/dl2| over 610-660 nm per 1-min spectrum, with the threshold."""
    d2 = qc["d2_max"][np.isfinite(qc["d2_max"]) & (qc["d2_max"] > 0)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.log10(d2), bins=80, color="0.55")
    ax.axvline(np.log10(cfg["d2_max"]), color="C3", lw=1.5)
    ax.set_xlabel("log10 max |d²R$_{rs}$/dλ²| over 610–660 nm (sr$^{-1}$ nm$^{-2}$), 2 nm resample")
    ax.set_ylabel("1-min spectra")
    ax.set_title(f"below threshold {cfg['d2_max']:g}: {100 * np.mean(qc['d2_ok']):.1f} % "
                 f"of {qc['d2_ok'].size:,}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step5_d2_distribution.png"), dpi=130)
    plt.close(fig)


def plot_rejected_examples(ds, qc, cfg, out, seed=0):
    """One rejected spectrum per QC rule, each passing the earlier rules."""
    wl = ds["wavelength"].values
    cases = (("solar time outside 09–17 h", ~qc["time_ok"]),
             ("negative R$_{rs}$ in 400–700 nm", qc["time_ok"] & ~qc["nonneg_ok"]),
             ("second-derivative noise", qc["time_ok"] & qc["nonneg_ok"] & ~qc["d2_ok"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (name, mask) in zip(axes, cases):
        i = _qc_example(ds, qc, mask, seed)
        ax.axhline(0, color="k", lw=0.5)
        if i is None:
            ax.text(0.5, 0.5, "no spectra fail this rule", ha="center", transform=ax.transAxes)
            ax.set_title(name, fontsize=9)
            continue
        r = ds["rrs"].values[i]
        ax.plot(wl, r, color="C0")
        t = pd.Timestamp(ds["time"].values[i])
        info = f"{t:%d %b %H:%M} UTC, solar {qc['solar_time'][i]:.1f} h"
        if "negative" in name:
            n0, n1 = cfg["negative_check_nm"]
            neg = (wl >= n0) & (wl <= n1) & (r < 0)
            ax.plot(wl[neg], r[neg], "o", color="C3", ms=3)
            ax.axvspan(n0, n1, color="C1", alpha=0.08)
        if "derivative" in name:
            lo, hi = cfg["d2_window_nm"]
            ax.axvspan(lo, hi, color="C1", alpha=0.15)
            info += f", max|d²| {qc['d2_max'][i]:.1e}"
            ins = ax.inset_axes([0.5, 0.5, 0.47, 0.45])
            g = cf_pipe.moana_grid(cfg)
            r2 = cf_pipe.shared_resampler()(r[None], wl, g)[0]
            sel = (g >= lo - 10) & (g <= hi + 10)
            ins.plot(g[sel], r2[sel], ".-", ms=2)
            ins.set_title("2 nm resample, 600–670 nm", fontsize=7)
            ins.tick_params(labelsize=6)
        ax.set_xlim(350, 800)
        ax.set_title(f"{name}\n{info}", fontsize=9)
        ax.set_xlabel("wavelength (nm)")
    axes[0].set_ylabel("R$_{rs}$ (sr$^{-1}$)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step5_rejected_examples.png"), dpi=130)
    plt.close(fig)


def plot_sigma_abs(per, pooled, cfg, out):
    """Per-spectrum robust NIR spread with sigma_abs and the factor-2 band."""
    sa = cfg["sigma_abs"]
    x = per[per > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.log10(x), bins=80, color="0.55")
    ax.axvline(np.log10(sa), color="C3", lw=1.5, label="σ_abs = 8.2×10⁻⁵")
    for f in (0.5, 2.0):
        ax.axvline(np.log10(sa * f), color="C3", ls="--", lw=0.8)
    ax.axvline(np.log10(np.median(per)), color="C0", lw=1.5, label="median")
    ax.set_xlabel("log10 per-spectrum 1.4826·MAD of R$_{rs}$ over 750–796 nm (sr$^{-1}$)")
    ax.set_ylabel("QC-passed 1-min spectra")
    ok = 0.5 <= np.median(per) / sa <= 2.0
    ax.set_title(f"median {np.median(per):.2e}, pooled {pooled:.2e} sr$^{{-1}}$ "
                 f"→ {'within' if ok else 'OUTSIDE'} a factor of 2 of σ_abs", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step5_sigma_abs.png"), dpi=130)
    plt.close(fig)


def step5(cfg):
    """Checkpoint 5: Step P3 QC (with the shared Step P4 resampler)."""
    out = report_dir(cfg)
    ds = xr.open_dataset(os.path.join(cache_dir(cfg), "amt24_1min_p1_p2.nc")).load()
    qc = cf_pipe.spectral_qc(ds, cfg)
    for k in ("solar_time", "time_ok", "nonneg_ok", "d2_max", "d2_ok", "keep"):
        ds["qc_" + k] = ("time", qc[k])
    ds.to_netcdf(os.path.join(cache_dir(cfg), "amt24_1min_p1_p3.nc"))
    plot_d2_distribution(qc, cfg, out)
    plot_rejected_examples(ds, qc, cfg, out)
    if qc["keep"].any():
        per, pooled = cf_pipe.nir_robust_spread(ds.isel(time=np.flatnonzero(qc["keep"])), cfg)
        plot_sigma_abs(per, pooled, cfg, out)
    else:
        per, pooled = np.array([np.nan]), np.nan
        print("no spectra pass QC; sigma_abs plot skipped")
    up = ds["rho_at_upper_bound"].values
    print("QC attrition:", cf_pipe.qc_attrition(qc))
    print("fail counts per rule (alone):",
          {k: int((~qc[k]).sum()) for k in ("time_ok", "nonneg_ok", "d2_ok")})
    print(f"rho_sky = 0.1 spectra: {int(up.sum())}, of which pass QC: {int((up & qc['keep']).sum())}")
    print(f"sigma_abs diagnostic: median {np.median(per):.2e}, pooled {pooled:.2e} sr-1 "
          f"(design 8.2e-05; ratio {np.median(per) / cfg['sigma_abs']:.2f})")


def plot_sst_along_cruise(jordan, one, hsas266, out):
    """Jordan uway_sst and the HSAS SST column against time; Jordan vs lat."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7))
    a1.plot(jordan["time"], jordan["sst"], color="C0", lw=0.8, label="Jordan uway_sst")
    a1.plot(pd.DatetimeIndex(one["time"].values), one["sst_hsas"].values, ".", ms=2,
            color="C1", label="HSAS column (1-min spectra)")
    if hsas266 is not None:
        a1.plot(hsas266[0], hsas266[1], "x", ms=3, color="0.5", label="HSAS column, DOY 266 (excluded)")
    a1.set_ylabel("SST (°C)")
    a1.set_ylim(-2, 35)
    if hsas266 is not None:
        bad = np.sum((hsas266[1] < -2) | (hsas266[1] > 35))
        a1.text(0.01, 0.95, f"DOY 266 HSAS: {bad} of {hsas266[1].size} plotted values off-scale "
                f"(max {np.nanmax(hsas266[1]):.0f})", transform=a1.transAxes, fontsize=7, va="top")
    a1.legend(fontsize=8, markerscale=3, loc="lower center")
    a1.set_title("SST along AMT24", fontsize=10)
    a2.plot(jordan["lat"], jordan["sst"], ".", ms=1, color="C0")
    a2.set_xlabel("latitude (°N)")
    a2.set_ylabel("Jordan uway_sst (°C)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step6_sst_along_cruise.png"), dpi=130)
    plt.close(fig)


def plot_sst_difference(diff, out):
    """HSAS minus Jordan (interpolated) at the 1-min spectra, DOY 266 excluded."""
    d = diff[np.isfinite(diff)]
    p16, p50, p84 = np.percentile(d, [16, 50, 84])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.clip(d, *np.percentile(d, [0.5, 99.5])), bins=80, color="0.55")
    ax.axvline(0, color="k", lw=0.6)
    ax.axvline(p50, color="C3")
    ax.set_xlabel("HSAS SST − Jordan uway_sst (°C)  [clipped at 0.5/99.5 pct]")
    ax.set_ylabel("1-min spectra")
    ax.set_title(f"n = {d.size:,}: median {p50:+.3f} °C, 16–84 % [{p16:+.3f}, {p84:+.3f}]",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step6_sst_difference.png"), dpi=130)
    plt.close(fig)


def step6(cfg):
    """Checkpoint 6: Jordan SST reader and the HSAS cross-check."""
    out = report_dir(cfg)
    jordan = cf_io.read_jordan_sst(cfg)
    one = xr.open_dataset(os.path.join(cache_dir(cfg), "amt24_1min_p1_p2.nc"))
    hsas266 = None
    files = cf_io.list_hsas_files(cfg)
    d266 = [d for d in files if d.day_of_year == 266]
    if d266:
        ds = cf_io.read_hsas_day(d266[0], cfg).isel(time=slice(None, None, 50))
        hsas266 = (pd.DatetimeIndex(ds["time"].values), ds["sst_hsas"].values)
    plot_sst_along_cruise(jordan, one, hsas266, out)
    j = cf_pipe.interp_sst(one["time"].values, jordan, cfg)
    diff = one["sst_hsas"].values - j
    plot_sst_difference(diff, out)
    doy = pd.DatetimeIndex(one["time"].values).day_of_year
    per_day = pd.Series(diff).groupby(doy).median()
    att = cf_pipe.attach_sst(one["time"].values, one["sst_hsas"].values, jordan, cfg)
    tab = pd.DataFrame({"doy": doy, "hsas": att["sst_hsas"], "jordan": np.isfinite(att["sst_jordan"]),
                        "src": att["sst_source"]})
    summ = tab.groupby("doy").agg(hsas_median=("hsas", "median"), hsas_min=("hsas", "min"),
                                  hsas_max=("hsas", "max"), jordan_frac=("jordan", "mean"))
    summ["n_fallback"] = tab.assign(fb=tab["src"] == "hsas").groupby("doy")["fb"].sum()
    summ.round(3).to_csv(os.path.join(out, "s1_step6_sst_by_day.csv"))
    print(summ.round(2).to_string())
    print("SST source over 1-min spectra:", pd.Series(att["sst_source"]).value_counts().to_dict())
    print(f"Jordan records {len(jordan):,}, {jordan['time'].min()} to {jordan['time'].max()}; "
          f"median spacing {jordan['time'].diff().median()}")
    print(f"1-min spectra with Jordan SST: {np.isfinite(j).sum():,} of {j.size:,}")
    print("HSAS - Jordan median by DOY (degC):", per_day.round(3).to_dict())


def _spectra_attrition(stream, cfg, out):
    """Spectra chain raw -> ... -> QC from the Step 4 CSV and the QC flags."""
    path = os.path.join(out, "s1_step4_attrition_by_day.csv")
    head = pd.read_csv(path)[["raw", "tilt", "geometry", "glint_selected"]].sum().to_dict() \
        if os.path.exists(path) else {}
    qc = {k: stream["qc_" + k].values.astype(bool) for k in ("time_ok", "nonneg_ok", "d2_ok", "keep")}
    if cfg.get("drop_rho_at_upper_bound") and "rho_at_upper_bound" in stream:
        qc["rho_ok"] = ~stream["rho_at_upper_bound"].values.astype(bool)
    qa = cf_pipe.qc_attrition(qc)
    qa.pop("glint_selected")
    return {**{k: int(v) for k, v in head.items()}, **qa}


def plot_attrition(spec, lab, out):
    """Two monotone bar charts: spectra chain and label chain."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, d, log, col in ((a1, spec, True, "C0"), (a2, lab, False, "C2")):
        names = list(d)
        cols = ["C1" if n == "daylight" else col for n in names]
        ax.bar(range(len(d)), list(d.values()), color=cols)
        for i, v in enumerate(d.values()):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        if log:
            ax.set_yscale("log")
    a1.set_title("AMT24 spectra (DOY 266 excluded)", fontsize=9)
    a2.set_title("AMT24 surface FCM labels (orange: daylight drop-out)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step7_attrition.png"), dpi=130)
    plt.close(fig)


def plot_cruise_map(surf, day, ds, jordan, out):
    """Track with all surface stations, daylight ones, and matched ones."""
    fig, ax = plt.subplots(figsize=(5, 8))
    ax.plot(jordan["lon"], jordan["lat"], color="0.8", lw=0.8, label="underway track")
    ax.plot(surf["lon"], surf["lat"], "o", ms=3, color="0.5", label=f"surface stations ({len(surf)})")
    ax.plot(surf["lon"][day], surf["lat"][day], "o", ms=7, mfc="none", color="C1",
            label=f"daylight ({int(day.sum())})")
    sc = ax.scatter(ds["lon"], ds["lat"], c=ds["n_in_bin"], s=30, cmap="viridis", zorder=3,
                    label=f"matched ({ds.sizes['sample']})")
    fig.colorbar(sc, ax=ax, label="n in bin", shrink=0.6)
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step7_cruise_map.png"), dpi=130)
    plt.close(fig)


def plot_matched_spectra(ds, out):
    """Matched spectra coloured by latitude, with +-sigma_Rrs bands."""
    wl = ds["wavelength"].values
    lat = ds["lat"].values
    cmap = plt.get_cmap("coolwarm")
    norm = matplotlib.colors.Normalize(-50, 50)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in np.argsort(np.abs(lat))[::-1]:
        c = cmap(norm(lat[i]))
        r, sg = ds["rrs"].values[i], ds["sigma_rrs"].values[i]
        ax.fill_between(wl, r - sg, r + sg, color=c, alpha=0.15, lw=0)
        ax.plot(wl, r, color=c, lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(350, 750)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("R$_{rs}$ (sr$^{-1}$)")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="latitude (°N)")
    ax.set_title(f"{ds.sizes['sample']} matched AMT24 samples, median ±σ_Rrs", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step7_matched_spectra.png"), dpi=130)
    plt.close(fig)


def plot_n_in_bin(ds, cfg, out):
    """Histogram of members per bin."""
    n = ds["n_in_bin"].values
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(n, bins=np.arange(0, 2 * cfg["match_window_min"] + 3) - 0.5, color="0.55")
    ax.set_xlabel(f"1-min spectra per bin (window ±{cfg['match_window_min']:g} min)")
    ax.set_ylabel("matched samples")
    ax.set_title(f"median {np.median(n):.0f}, min {n.min()}, max {n.max()}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step7_n_in_bin.png"), dpi=130)
    plt.close(fig)


def plot_sigma_terms(ds, stream, out):
    """Median sigma_bin, sigma_floor, |glint|, final sigma per band; plus the
    S1.3 sanity check (provider - ours, half 16-84 % range, QC-passed)."""
    wl = ds["wavelength"].values
    med = lambda v: np.nanmedian(np.abs(ds[v].values), axis=0)
    keep = stream["qc_keep"].values.astype(bool)
    d = (stream["rrs_provider"] - stream["rrs"]).values[keep]
    p16, p84 = np.nanpercentile(d, [16, 84], axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for v, lab, st in (("sigma_bin", "σ_bin", "-"), ("sigma_floor", "σ_floor", "-"),
                       ("glint_ambiguity", "|Δ_glint|", "-"), ("sigma_rrs", "final σ_Rrs", "-")):
        ax.plot(wl, med(v), st, lw=1.6 if v == "sigma_rrs" else 1.1, label=lab)
    ax.plot(wl, (p84 - p16) / 2, "k:", lw=1, label="provider − ours, half 16–84 % (1-min)")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 5e-3)                 # |glint| has near-zero bands
    ax.set_xlim(350, 750)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("median over matched samples (sr$^{-1}$)")
    for b in (443.0, 555.0, 665.0):
        j = int(np.argmin(np.abs(wl - b)))
        print(f"  {b:.0f} nm medians: sigma_bin {med('sigma_bin')[j]:.1e}, floor "
              f"{med('sigma_floor')[j]:.1e}, |glint| {med('glint_ambiguity')[j]:.1e}, "
              f"final {med('sigma_rrs')[j]:.1e}, provider-ours {(p84 - p16)[j] / 2:.1e}")
    dom = np.mean(ds["sigma_bin"].values >= np.sqrt(ds["sigma_floor"].values ** 2
                                                    + ds["glint_ambiguity"].values ** 2), axis=0)
    print("  fraction of samples where sigma_bin sets sigma, 443/555/665 nm:",
          [round(float(dom[int(np.argmin(np.abs(wl - b)))]), 2) for b in (443.0, 555.0, 665.0)])
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step7_sigma_terms.png"), dpi=130)
    plt.close(fig)


def step7(cfg):
    """Checkpoint 7: matchup, binning, sigma_Rrs, member spectra."""
    out = report_dir(cfg)
    stream = xr.open_dataset(os.path.join(cache_dir(cfg), "amt24_1min_p1_p3.nc")).load()
    jordan = cf_io.read_jordan_sst(cfg)
    rad_days = list(cf_io.list_hsas_files(cfg))
    rad_days = [d for d in rad_days if d.day_of_year not in cfg["exclude_radiometry_doy"]]
    ds, lab_att, table = cf_pipe.build_matched(stream, jordan, cfg, rad_days)
    ds.attrs["provenance"] = cf_pipe.provenance(cfg, [], hash_files=False)
    check_contract(ds)
    ds.to_netcdf(os.path.join(cache_dir(cfg), "amt24_matched_step7.nc"))
    spec_att = _spectra_attrition(stream, cfg, out)
    plot_attrition(spec_att, lab_att, out)
    surf, _, _ = cf_pipe.afc_surface_labels("AMT24", cfg)
    plot_cruise_map(surf, np.asarray(cf_pipe.daylight_mask(surf, cfg)), ds, jordan, out)
    plot_matched_spectra(ds, out)
    plot_n_in_bin(ds, cfg, out)
    plot_sigma_terms(ds, stream, out)
    table.to_csv(os.path.join(out, "s1_step7_labels_by_qc_rule.csv"), index=False)
    pd.Series({**spec_att, **lab_att}).to_csv(os.path.join(out, "s1_step7_attrition.csv"))
    print("spectra:", spec_att)
    print("labels:", lab_att)
    print(table.to_string(index=False))
    print("SST source of matched samples:", pd.Series(ds["sst_source"].values).value_counts().to_dict())
    print("censored per taxon:", dict(zip(["pro", "syn", "peuk"], ds["censored"].sum("sample").values.tolist())),
          "| in Lange window:", int(ds["in_lange_window"].sum()))


def diag_unmatched(cfg):
    """Checkpoint-7 diagnostic: for each daylight label on a radiometry day
    with no 1-min spectrum in its window, which Step P1 screen removed the
    raw spectra (counts within +-window, each screen alone and in sequence,
    and the median geometry)."""
    out = report_dir(cfg)
    table = pd.read_csv(os.path.join(out, "s1_step7_labels_by_qc_rule.csv"), parse_dates=["time"])
    lost = table[table["glint_selected"] == 0]
    rows = []
    w = pd.Timedelta(minutes=cfg["match_window_min"])
    for _, r in lost.iterrows():
        ds = cf_io.read_hsas_day(r["time"].normalize(), cfg)
        sel = ds.sel(time=slice(r["time"] - w, r["time"] + w))
        n = sel.sizes["time"]
        row = {"station": r["station"], "time": r["time"], "lat": r["lat"], "raw": n}
        if n:
            sc = cf_pipe.geometry_screen(sel, cfg)
            row.update({"tilt_fail": int((~sc["tilt_ok"]).sum()),
                        "zenith_fail": int((~sc["zenith_ok"]).sum()),
                        "dphi_fail": int((~sc["dphi_ok"]).sum()),
                        "after_tilt": int(sc["tilt_ok"].sum()),
                        "after_geometry": int(sc["keep"].sum()),
                        "median_tilt": round(float(np.median(sc["tilt"])), 2),
                        "median_zenith": round(float(np.median(sel["solar_zenith"])), 1),
                        "median_abs_dphi": round(float(np.median(sc["abs_dphi"])), 1),
                        "dphi_range": f"{sc['abs_dphi'].min():.0f}-{sc['abs_dphi'].max():.0f}"})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "s1_step7_unmatched_diagnostic.csv"), index=False)
    print(res.to_string(index=False))


CRUISE_COLOURS = {"AMT23": "C0", "AMT25": "C1", "AMT28": "C2"}


def plot_transfer_dt_dist(ds, out):
    """|dt| and distance histograms per cruise."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for c, col in CRUISE_COLOURS.items():
        m = ds["cruise"].values == c
        a1.hist(ds["dt_hours"].values[m], bins=np.arange(-1.5, 1.55, 0.1), histtype="step",
                lw=1.5, color=col, label=f"{c} ({m.sum()})")
        a2.hist(ds["dist_km"].values[m], bins=np.arange(0, 10.5, 0.5), histtype="step",
                lw=1.5, color=col)
    a1.set_xlabel("Δt = FCM sample time − optics time (h)")
    a2.set_xlabel("distance optics–cast (km)")
    a1.set_ylabel("pairs")
    a1.legend(fontsize=8)
    a1.set_title(f"max |Δt| {np.abs(ds['dt_hours']).max().item():.2f} h", fontsize=9)
    a2.set_title(f"max distance {ds['dist_km'].max().item():.2f} km", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step8_dt_distance.png"), dpi=130)
    plt.close(fig)


def plot_transfer_spectra(ds, out):
    """Transfer spectra by cruise, coloured by latitude."""
    cmap, norm = plt.get_cmap("coolwarm"), matplotlib.colors.Normalize(-50, 50)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    wl = ds["wavelength"].values
    for ax, c in zip(axes, CRUISE_COLOURS):
        m = np.flatnonzero(ds["cruise"].values == c)
        for i in m:
            ax.plot(wl, ds["rrs"].values[i], color=cmap(norm(ds["lat"].values[i])), lw=1)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{c}: {m.size} samples", fontsize=9)
        ax.set_xlabel("wavelength (nm)")
    axes[0].set_ylabel("R$_{rs}$ (sr$^{-1}$), uncorrected")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="latitude (°N)")
    fig.savefig(os.path.join(out, "s1_step8_transfer_spectra.png"), dpi=130)
    plt.close(fig)


def plot_transfer_sigma(ds, cfg, out):
    """Median sigma_file and sigma_floor per band per cruise, with the AMT24
    training sigma_Rrs median (Step 7 cache) for scale comparison."""
    wl = ds["wavelength"].values
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for c, col in CRUISE_COLOURS.items():
        m = ds["cruise"].values == c
        ax.plot(wl, np.nanmedian(ds["sigma_file"].values[m], axis=0), color=col, lw=1.3,
                label=f"{c} σ_file")
        ax.plot(wl, np.nanmedian(ds["sigma_floor"].values[m], axis=0), color=col, lw=1, ls="--",
                label=f"{c} σ_floor")
        ax.plot(wl, np.nanmedian(ds["sigma_rrs"].values[m], axis=0), color=col, lw=2.2, alpha=0.5,
                label=f"{c} final σ_Rrs")
    ax.plot(wl, ds["glint_term"].values, color="C4", lw=1, ls=":", label="glint term (AMT24 median)")
    path = os.path.join(cache_dir(cfg), "amt24_matched_step7.nc")
    if os.path.exists(path):
        tr = xr.open_dataset(path)
        tmed = np.nanmedian(tr["sigma_rrs"].values, axis=0)
        ax.plot(tr["wavelength"], tmed, "k-", lw=1.8, label="AMT24 training σ_Rrs (final)")
        for b in (443.0, 555.0, 665.0):
            t = np.interp(b, tr["wavelength"].values, tmed)
            f = np.interp(b, wl, np.nanmedian(ds["sigma_rrs"].values, axis=0))
            print(f"  {b:.0f} nm: training sigma {t:.2e}, transfer sigma {f:.2e}, ratio {t / f:.2f}")
    ax.set_yscale("log")
    ax.set_xlim(400, 700)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("median over samples (sr$^{-1}$)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_step8_sigma_file_vs_floor.png"), dpi=130)
    plt.close(fig)


def step8(cfg):
    """Checkpoint 8: transfer set (S1.5)."""
    out = report_dir(cfg)
    stream = xr.open_dataset(os.path.join(cache_dir(cfg), "amt24_1min_p1_p3.nc")).load()
    ds, att = cf_pipe.build_transfer(cfg, glint_ref=cf_pipe.glint_reference(stream, cfg))
    ds.attrs["provenance"] = cf_pipe.provenance(cfg, [], hash_files=False)
    check_contract(ds)
    ds.to_netcdf(os.path.join(cache_dir(cfg), "transfer_step8.nc"))
    att.to_csv(os.path.join(out, "s1_step8_attrition.csv"), index=False)
    plot_transfer_dt_dist(ds, out)
    plot_transfer_spectra(ds, out)
    plot_transfer_sigma(ds, cfg, out)
    print(att.to_string(index=False))
    print("censored per taxon:", dict(zip(["pro", "syn", "peuk"], ds["censored"].sum("sample").values.tolist())))
    print("SST source:", pd.Series(ds["sst_source"].values).value_counts().to_dict())
    sb = ds["sigma_file"].values >= ds["sigma_rrs"].values      # sigma_file wins the max
    print("fraction of bands where sigma_file sets sigma, by cruise:",
          {c: round(float(np.nanmean(sb[ds["cruise"].values == c])), 2) for c in CRUISE_COLOURS})


def step9(cfg):
    """Checkpoint 9: one end-to-end run from raw inputs; write and check the
    deliverables; print and save the summary table."""
    summ = cf_pipe.run_stage1(cfg)
    summ.to_csv(os.path.join(report_dir(cfg), "s1_step9_summary.csv"), index=False)
    root = cf_pipe.derived_root(cfg)
    print(summ.T.to_string(header=False))
    for f in ("amt24_matched.nc", "transfer_amt23_25_28.nc", "amt24_rrs_1min.nc",
              "attrition_amt24.csv", "attrition_transfer.csv"):
        p = os.path.join(root, f)
        print(f"{f:28s} {os.path.getsize(p) / 1e6:8.2f} MB")
    print(pd.read_csv(os.path.join(root, "attrition_amt24.csv")).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int)
    ap.add_argument("--quicklook", action="store_true")
    ap.add_argument("--diag-lnir", action="store_true", help="checkpoint-4 L_NIR bound diagnostic")
    ap.add_argument("--diag-unmatched", action="store_true", help="checkpoint-7 lost-label diagnostic")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--doy", type=int, default=280, help="raw-example day (step 2)")
    args = ap.parse_args()
    cfg = copy.deepcopy(cf_pipe.DEFAULT_PIPELINE)
    if args.quicklook:
        quicklook_spectra(cfg, args.n, args.seed)
    if args.diag_lnir:
        diag_lnir(cfg)
    if args.diag_unmatched:
        diag_unmatched(cfg)
    if args.step == 1:
        step1(cfg)
    elif args.step == 2:
        step2(cfg, args.doy)
    elif args.step == 3:
        step3(cfg)
    elif args.step == 4:
        step4(cfg)
    elif args.step == 5:
        step5(cfg)
    elif args.step == 6:
        step6(cfg)
    elif args.step == 7:
        step7(cfg)
    elif args.step == 8:
        step8(cfg)
    elif args.step == 9:
        step9(cfg)
