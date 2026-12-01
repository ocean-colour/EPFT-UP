Written by Opus 5.5 and Billy Li.

# Claude Fun — design document

## 0. How to use this document

Claude Fun is implemented in **four stages, each in its own chat** with a fresh
Claude instance. Each stage builds independent modules that can be tested,
plotted and bug-fixed on their own, so that Billy can review every step before
the next one starts.

| stage | builds | consumes | produces |
|---|---|---|---|
| **1 — Data** | data readers and the full pipeline, including SST and the transfer set | raw files (A6) | the stage-to-stage data files (A4.1), data plots |
| **2 — Model** | tokenisation, architecture, loss, prediction, attribution methods, synthetic data | nothing from Stage 1 except the file *schema* (A4.1) | model code tested on synthetic data, architecture and synthetic-test plots |
| **3 — Training** | folds, standardisation, augmentation, trainer | Stage 1 files, Stage 2 code | trained runs (A4.2), training plots |
| **4 — Validation** | metrics, baselines, robustness, transfer, attribution on real data | Stage 1 files, Stage 2 code, Stage 3 runs | validation report and plots |

**If you are the agent for Stage N:**

1. Read **Part A** in full: purpose, decisions, working agreement, the
   stage-to-stage contracts, code conventions, sources.
2. Read **your stage's brief in Part B**, and the stage reports of earlier
   stages (A3, item 7).
3. Do not implement anything belonging to another stage. Other briefs are
   reference only.

Part C lists work that belongs to a later phase.

**Status.** Stages 1 and 2 are complete (see their reports). The underway FCM
samples became available afterwards, so Stage 1 has an **amendment, S1.10**,
run in a new Stage 1 chat **before Stage 3 starts**. Stage 2 needs no change.

# Part A — Shared context (all stages)

## A1. Purpose and scope

This design document describes Claude Fun, a sub-project of EPFT-UP where we reproduce MOANA's (Lange et al. 2020) capabilities and improve upon it purely by incorporating more data and using a bigger model. We do not attempt to incorporate more physics/biology for this model. The objective is to probe the amount of skill a machine learning model can pick up from Rrs spectra (plus SST, as in MOANA) paired with cell counts alone, given as much currently available data as we can, and without additional ocean modelling, nutrient constraints, or radiative transfer modelling. This document is the brief for the Claude instances that implement it, one stage per chat (§0).

To allow for sufficient skill and good scientific usage, we plan to use a Bayesian fully connected neural network for the model. With MOANA, the learning is heavily limited to correlations between large-scale spectral features and water mass/location/time, and thus cell counts. For Claude Fun, the network should be large enough to learn patterns beyond correlations between broad spectral shape and cell counts, including possible spectral features that represent the cells themselves.

The model output is a predicted mean and uncertainty for the cell abundances of *Prochlorococcus*, *Synechococcus*, and picoeukaryotes, jointly Gaussian in log10(cells mL⁻¹) with a 3×3 covariance, so correlations between taxa are kept (S2.3). Every marginal of a multivariate Gaussian is itself Gaussian, so the reported per-taxon mean and σ are exactly what a diagonal model would report, and the comparison with MOANA is unchanged. Unlike MOANA, *Prochlorococcus* is also represented in log space. Because the output is a normal distribution, the model is trained with a Gaussian negative log-likelihood. The Bayesian treatment adds a KL-divergence term between the posterior over network weights and a weight prior (S2.4). No prior distribution on the cell counts themselves is used: the aim is to measure what the model learns from data alone.

The model input is designed to accept as many types of data as possible without losing input information. MOANA uses only the AMT cruises, which are spatially and temporally limited and represent only a few populations. We intend to at least incorporate SeaFlow+PACE, with SeaFlow data from the Ribalet lab (UW) matched to PACE observations. MOANA degrades the input spectra to a fixed grid, whereas we intend the model to read spectra of any resolution. The input is therefore a set of per-band tokens (λ, Rrs, σ_Rrs), where σ_Rrs is the Rrs uncertainty, read by an attention encoder (S2.2–S2.3). Instrument bandwidth (FWHM) is deliberately not an input: with only a few instruments it would act as an instrument label and could add bias and spurious correlation rather than information.

For the current phase, we train this model on the AMT24 cruise data and compare it to MOANA. We then apply the trained model to AMT23/25/28, and finally test it on SeaFlow+PACE pairs. Spectral attribution maps show which wavelengths drive each prediction (S4.7). In the following phase (next design document, outline in C3), we will train on both AMT and SeaFlow+PACE, and develop a data processor that ingests the different input data forms.

### A1.1 What this phase can and cannot show

AMT24 gives few independent labels. From the CTD bottles alone, Stage 1
matched **26 labels** (68 casts → 35 in daylight → 33 on radiometry days → 26
with spectra passing the screens; the 7 losses are casts where the ship's
heading on station put every spectrum outside the Δϕ window). The underway FCM
samples (S1.10) add labels taken while the ship is steaming, which is also
when the radiometer geometry is usually good; their count comes from the S1.10
attrition table. Lange's combined training set had n = 73–78. That is enough to validate the pipeline, the architecture, uncertainty calibration and resolution robustness, and to compare against MOANA on equal footing. It is not enough to support a large network or to demonstrate learning of fine spectral features; that test belongs to the next phase. This phase therefore uses deliberately small defaults (S2.3) and treats "bigger model" as a next-stage question.

## A2. Decisions log

Settled decisions. Do not reopen them; if your work seems to require a change,
stop and ask Billy (A3).

- Inherited from `moana_design.md` Q&A #28–35: never read the `.dat` CSVs;
  provider `matrix_rrs` is a cross-check only; median binning over ±15 min;
  ≤10 m shallowest-bottle depth rule; Jordan `uway_sst` as primary SST.
- **Underway FCM samples are included, as in Lange et al. 2020 / MOANA**: they
  join the CTD samples in one AMT24 training set, matched to radiometry with the
  same rules (S1.10). This supersedes Q&A #35's CTD-only handicap.
- Stage 1's approved deviations (Stage 1 report, *Deviations*) supersede the
  corresponding text in S1; for example DOY 266 is excluded, σ_Rrs includes a
  glint-model term, and the AMT28 detection limit is 1.521 cells mL⁻¹.
- Data root is `$OS_COLOR/AMT` (every cruise under the `AMT/` parent folder).
- σ in the tokens is the Rrs uncertainty; no bandwidth (FWHM) input.
- No prior on cell counts; the only prior is on network weights.
- SST is a model input.
- σ floor: f_rel = 0.027, σ_abs = 8.2×10⁻⁵ sr⁻¹ (S1.3).
- Detection limits and analysed volumes come from the AFC files; FCM sample
  time is AFC time + 45 min; samples with non-zero bottle flags are excluded
  (S1.2, Step P5).
- Joint 3×3 covariance between taxa, `corr_mode = "shared"` by default;
  per-taxon marginals are the MOANA-comparable products (S2.3).
- Validation: held-out cruises AMT23/25/28 are the primary comparison (S4.2).
- Spectral attribution maps are included (S2.7, S4.7). Simulated SeaFlow+PACE
  data are left out: no construction (same-day-other-year pairing, Hydrolight
  simulations) adds real information.
- Implementation is split into the four stages of §0.

## A3. Working agreement (every stage)

Billy is the domain lead and must be able to follow and check every step. The
previous single-chat attempt got ahead of him; these rules exist to prevent
that.

1. **Scope.** Implement only your stage. Do not edit modules owned by another
   stage (A5). If you find a bug upstream, stop, describe it with a minimal
   reproduction, and wait: it is fixed in that stage's chat.
2. **Pace.** Work through your brief's steps in order. At every ⏸ checkpoint,
   stop and show Billy what you did: files changed, test results, the plots.
   Wait for his OK before continuing. Do not batch several steps into one.
3. **Explain for review.** At each checkpoint, give a short plain-language
   summary: what the code does, which choices you made and why, and what could
   still be wrong. Keep functions short (aim for under ~60 lines) and named
   for what they do, so Billy can read them.
4. **No silent decisions.** Anything this document does not specify is a
   question for Billy. Ask it, with your proposed default, and record it in
   the stage report. Never change a threshold or default on your own.
5. **Plots are the primary check.** Every plot in your brief says what a
   correct result looks like. At the checkpoint, state for each plot whether it
   matches. If one does not, stop and investigate before moving on.
6. **Tests.** Write tests with the code. Run your stage's whole test file
   before each checkpoint and report the pass/fail counts.
7. **Handoff.** Finish with a stage report,
   `<DERIVED_ROOT>/reports/stageN/stageN_report.md`, with these headings:
   *What was built* (modules, public functions); *How to run it* (commands);
   *Tests* (counts, anything skipped); *Plots* (each figure with a one-line
   verdict); *Numbers to remember* (counts and values the next stage relies
   on); *Deviations from the design* (should be none, or approved by Billy);
   *Open questions*. The next stage reads this report instead of your code.

## A4. Stage-to-stage contracts

`DERIVED_ROOT = <AMT_ROOT>/AMT24/derived/claude_fun/`. The repo stays data-free.

### A4.1 Spectra–label datasets (written by Stage 1; schema also used by Stage 2's synthetic data)

One netCDF file per dataset, every one with the same layout, so later stages
never need the pipeline code:

| name | dims | units | meaning |
|---|---|---|---|
| `wavelength` | (wavelength) | nm | coordinate, increasing; differs between datasets |
| `taxon` | (taxon) | — | coordinate: `pro`, `syn`, `peuk` |
| `rrs` | (sample, wavelength) | sr⁻¹ | spectrum used by the model; NaN = band missing |
| `sigma_rrs` | (sample, wavelength) | sr⁻¹ | final Rrs uncertainty, floor already applied (S1.3) |
| `member_rrs`, `member_valid` | (sample, member, wavelength), (sample, member) | sr⁻¹, bool | individual 1-min spectra of each bin, for replicate augmentation; optional (AMT24 only) |
| `sst` | (sample) | °C | SST input |
| `abundance` | (sample, taxon) | cells mL⁻¹ | raw abundance; NaN = missing; 0 only where censored |
| `censored` | (sample, taxon) | bool | below detection limit |
| `dl` | (sample, taxon) | cells mL⁻¹ | detection limit (one event) |
| `n_events` | (sample, taxon) | — | counted events (abundance × V); NaN if V unknown |
| `time`, `lat`, `lon` | (sample) | UTC, °N, °E | FCM sample time and position |
| `station`, `cruise` | (sample) | — | identifiers; for underway samples `station` is the underway sample ID |
| `sample_type` | (sample) | — | `ctd` or `underway` (S1.10) |
| `group` | (sample) | — | fold-grouping key: samples that share water or spectra share a group (S1.10); folds never split a group |

Global attribute `provenance`: JSON with the config dict, input file hashes,
git hash and creation time. A function `check_contract(ds)` in `contract.py`
(owned by Stage 1, read-only for other stages) asserts this layout; every
stage calls it on any dataset it reads or writes. `sample_type` and `group` are
required only with `check_contract(ds, require_groups=True)`, which Stage 1
uses for its written files; the default stays `False`, so Stage 2's synthetic
data and tests pass unchanged. Code that needs a group and finds none uses
`station`.

Files Stage 1 writes to `DERIVED_ROOT`:

- `amt24_matched.nc` — AMT24 training set (contract above).
- `transfer_amt23_25_28.nc` — transfer set (contract above, plus `dt_hours`,
  `dist_km` and the Brewin QC columns).
- `amt24_rrs_1min.nc` — the screened 1-min stream with per-step QC flags,
  ρ_sky, L_NIR and the provider-Rrs cross-check channel (diagnostics only; no
  later stage depends on it).
- `attrition_amt24.csv`, `attrition_transfer.csv`.

### A4.2 Trained runs (written by Stage 3, read by Stage 4)

`DERIVED_ROOT/runs/<run_id>/`:

- `config.json` — `DEFAULT_MODEL`, `DEFAULT_TRAIN`, data file hashes, seeds.
- `folds.json` — scheme → fold → held-out stations.
- `fold_<scheme>_<k>/` and `final/` (trained on all samples), each with
  `model.weights.h5`, `standardisation.json` (`s_R`, label and SST mean and
  standard deviation, fitted on that fold's training samples only) and
  `history.csv` (per-epoch NLL, KL, total loss, learning rate).

Stage 4 loads a run only through Stage 2's `load_model(run_dir)` and
`predict(model, ds, standardisation, T)` (S2.5), which return an
`xarray.Dataset` with `mean` (sample, taxon), `cov_aleatoric`, `cov_epistemic`,
`cov_total` (sample, taxon, taxon2), `sigma` (sample, taxon) and `corr`
(sample, taxon, taxon2), all in log10(cells mL⁻¹).

## A5. Code layout, ownership and conventions

```
epft_up/claude_fun/
    cf_design.md       # this document
    __init__.py        # public surface; each stage adds its own functions
    contract.py        # Stage 1: check_contract() for A4.1
    io.py              # Stage 1: .sav, AFC/BODC, Jordan SST, Brewin readers
    pipeline.py        # Stage 1: Steps P1–P5, sigma, transfer set; DEFAULT_PIPELINE
    algorithm.py       # Stage 2: tokens, model, loss, predict, load_model; DEFAULT_MODEL
    attribution.py     # Stage 2: occlusion, integrated gradients
    synthetic.py       # Stage 2: synthetic datasets in the A4.1 schema; DEFAULT_SYNTH
    train.py           # Stage 3: folds, standardisation, augmentation, trainer; DEFAULT_TRAIN
    validation.py      # Stage 4: metrics, baselines, robustness, transfer, MOANA Jacobian
    reference/lange2020_tables.csv   # Stage 4: published numbers
    scripts/stageN_plots.py          # each stage: its verification plots
epft_up/data/moana/    # vendored LUTs (sha256-pinned); used via epft_up.moana in Stage 4
epft_up/tests/
    test_cf_data.py    # Stage 1
    test_cf_model.py   # Stage 2 (plus cf_helpers.py: a minimal fit loop for tests)
    test_cf_train.py   # Stage 3
    test_cf_validation.py   # Stage 4
```

Each test file must run on its own. Tests that need real data are skipped
unless `$OS_COLOR` is set.

Per the project conventions and Q&A decisions: **methods, not classes** — the
natural state objects are plain dicts/`xarray.Dataset`s passed explicitly
(exception: custom Keras layers, S2.6); imports at top; every method's
docstring lists inputs/outputs; inline comments explain the *why* (especially
every Lange threshold, each of which cites the paper section). All thresholds
and paths live in module-level config dicts (`DEFAULT_PIPELINE`, including
`AMT_ROOT`; `DEFAULT_MODEL`; `DEFAULT_SYNTH`; `DEFAULT_TRAIN`), so a run's provenance is a
serialisable dict (all three, plus git hash, input file hashes and seeds),
matching the IOPtics provenance habit. Plotting (matplotlib, `Agg`) goes in the
report scripts, not the package.

Figures go to `<DERIVED_ROOT>/reports/stageN/`, PNG, one figure per check,
with axis labels and units.

Dependencies: `numpy`, `scipy` (`io.readsav`, `optimize`), `pandas`,
`pyarrow` (parquet), `h5py`, `xarray`, `netCDF4` (xarray backend),
`tensorflow` (≥ 2.16, ships Keras 3), `matplotlib` (plot scripts only),
`pytest`; `earthaccess` only for the later SeaFlow+PACE test (C1).

## A6. Sources of truth

All AMT paths are relative to one config key, `AMT_ROOT = $OS_COLOR/AMT` (confirmed: every cruise sits under the `AMT/` parent folder).

| source | path / origin | used for |
|---|---|---|
| AMT24 HyperSAS Level-2 (PML) | `<AMT_ROOT>/AMT24/Radiometry/level2/<yyyyddd>/AMT24_HSAS_<yyyy-ddd>.sav` — `.sav` files only | training inputs |
| AMT24 flow cytometry (BODC; Tarran & Zubkov 2020) | `<AMT_ROOT>/AMT24/AMT24_JR20140922_AFC_Dataset.csv` | training labels (CTD) |
| AMT24 underway flow cytometry | `<AMT_ROOT>/AMT24/<underway file>` — **Billy to supply the file name** | training labels (underway, S1.10) |
| AMT23 / 25 / 28 flow cytometry (BODC) | `<AMT_ROOT>/AMT23/AMT23_JR20131005_AFC_Dataset.csv`, `<AMT_ROOT>/AMT25/AMT25_JR15001_AFC_Dataset.csv`, `<AMT_ROOT>/AMT28/AMT28_JR18001_AFC_Dataset.csv` | transfer-test labels (S1.5) |
| Brewin et al. 2023 AMT optical compilation (BODC) | `<AMT_ROOT>/AMT24/BODC_data_AMT_modern_and_historical_optical_observations.csv` | transfer-test Rrs, σ_Rrs and SST for AMT23/25/28 (S1.5); calibration of the σ floor (S1.3). Covers AMT23/25/26/28 only — no AMT24 rows |
| Jordan et al. 2025 netCDF (Zenodo) | `<AMT_ROOT>/AMT24/amt24_final_with_debiased_chl.nc` | primary SST, `uway_sst` (Step P5) |
| BODC series documentation for the AFC deposits | BODC metadata reports (e.g. AMT24: series 2009640) | parameter-code → taxon mapping, qualifier flags (Step P5) |
| Lin et al. 2022, *Opt. Express* 30, 45648 | paper | context for the σ floor (S1.3) |
| Lange et al. 2020, Table 1 (and Table 2 CTD-only rows) | transcribed to `epft_up/claude_fun/reference/lange2020_tables.csv` | published reference numbers (S4.4) |
| `epft_up.moana` | in-repo | MOANA retrained on identical folds; published MOANA on held-out cruises (S4.4) |
| SeaFlow v2 cell counts | Ribalet lab, UW server | later SeaFlow+PACE test (C1) |
| PACE OCI L2 Rrs | NASA, via `earthaccess` | later SeaFlow+PACE test (C1) |

The vendored MOANA LUTs (`epft_up/data/moana/`) are used only through `epft_up.moana` for the baseline, not by Claude Fun's model.

# Part B — Stage briefs

## Stage 1 — Data

### S1.1 Goal, scope and ownership

Build the complete data pipeline: read every raw source, run pipeline Steps
P0–P5 (screening, glint correction, QC, matchup, binning), attach SST, compute
σ_Rrs, build the AMT23/25/28 transfer set, and write the A4.1 files with plots
that let Billy verify each step. Owns `contract.py`, `io.py`, `pipeline.py`,
`scripts/stage1_plots.py`, `tests/test_cf_data.py`. Nothing about the model.

### S1.2 Pipeline Steps P0–P5

Copied from `EPFT-UP/docs/design/moana_design.md`, with these **Claude Fun changes**:

1. **Step P3 noise filter** is evaluated on a QC-only 2 nm resample (identical to Lange); only the keep/drop flag is carried forward.
2. **Step P4 resampling is QC/baseline-only.** The model consumes spectra on the native 3.5 nm grid.
3. **Step P5** stores a per-band σ_Rrs, keeps the member 1-min spectra of each bin (for replicate augmentation, S3.4), reads BODC qualifier flags, and handles zero / below-detection counts.
4. The training matrix is spectra × 141 native bands (the model then selects its wavelength range, S2.2), not × 124.

#### Step P0 — ingest (`io.py`)

Read the per-day IDL saves
`<AMT_ROOT>/AMT24/Radiometry/level2/<yyyyddd>/AMT24_HSAS_<yyyy-ddd>.sav` via
`scipy.io.readsav`: arrays `matrix_lt`, `matrix_li`, `matrix_es`, `matrix_rrs`,
each `(n_spectra, 158)`. **Never read the CSVs** — `*_ES.dat` is a
byte-identical copy of `*_LT.dat` on all 37 days (Q&A #28).

Column layout (all four matrices identical): columns 0–13 ancillary
(ship start time, time [decimal hr UTC], lat, lon, pressure, PAR, wind dir,
wind speed [m s⁻¹], ship orientation, salinity, SST, **Δ-azimuth [deg]**,
azimuth, solar zenith), columns 14–154 the spectrum on 306.0–796.0 nm at
exactly 3.5 nm (141 bands), columns 155–157 THS compass, pitch [deg],
roll [deg]. The reader returns a tidy structure (per-day dict or `xarray`)
with the wavelength axis explicit, so no downstream code ever indexes raw
columns.

Known data facts the reader must respect: DOY 267, 273, 298 are absent
(273 and 298 are inside Lange's 30 Sep–1 Nov window — PML follow-up, Q&A #30);
DOY 266's ancillary SST/salinity are garbage (pre-departure transit) but its
radiometry is well-formed; everything is daylight-only at ~0.86 s cadence,
993,417 spectra total.

#### Step P1 — geometry screening (`pipeline.py`)

Exact Lange et al. thresholds (their §2.3, our verbatim extraction 2026-08-16):

| screen | keep | source |
|---|---|---|
| tilt (from pitch & roll) | `tilt < 5°` | Lange step 3 |
| solar zenith | `10° < θ₀ < 80°` | Lange step 3 |
| relative azimuth Δϕ | `50° < Δϕ < 170°` | Lange step 4 |

Tilt is computed from the pitch/roll columns
(`tilt = acos(cos(pitch)·cos(roll))`, the standard small-angle-exact form).
Δϕ: the files carry a signed `DELTA-AZIMITH-ANGLE` spanning −165°…+64°; Lange's
convention is `Δϕ = ϕ_sensor − ϕ_sun`. We screen on `|Δϕ|` after verifying the
file's convention against the azimuth and heading columns on a few clear days —
recorded as a pipeline unit check, not assumed.

#### Step P2 — glint minimisation and Rrs (`pipeline.py`)

Lange's two-part scheme, applied to the screened stream:

1. **1-minute selection:** partition each day into 1-minute intervals; within
   each interval keep only the spectrum with the minimum mean `Lt(750–800 nm)`.
   This collapses ~70 samples/min to 1 and is itself the first glint filter.
2. **Per-spectrum correction:** solve
   `min_{ρ_sky, L_NIR} Σ_{λ=750}^{800} | Lt(λ) − ρ_sky·Lsky(λ) − L_NIR |`
   (an L1 fit — two parameters, ~14 bands at 3.5 nm; small fixed iteration or
   `scipy.optimize`), then
   `Lw(λ) = Lt(λ) − ρ_sky·Lsky(λ) − L_NIR` and `Rrs(λ) = Lw(λ)/Ed(λ)`.

Bounds: `ρ_sky ∈ [0, 0.1]`, `L_NIR ≥ 0`, both recorded per spectrum as
diagnostics (their distributions are themselves a QC product — a ρ_sky pile-up
at a bound flags bad intervals).

The provider's own `matrix_rrs` (fixed ρ = 0.0280, no NIR offset, no screening —
established empirically, prompt-8 report) is retained as a **cross-check
channel** only (Q&A #29): the pipeline can emit both and difference them.

#### Step P3 — spectral QC (`pipeline.py`)

Lange's three post-processing screens, applied to the 1-min Rrs:

1. **Local time in [09:00, 17:00].** "Local" is not defined in the paper; we
   use **solar time** (`UTC + lon/15°` hours), which is the only definition
   that makes sense on a meridional transect, and record it as an assumption.
2. **No negative Rrs in 400–700 nm** (evaluated on the native 3.5 nm grid).
3. **Second-derivative noise filter:** drop spectra with
   `|d²Rrs/dλ²| > 2×10⁻⁴ sr⁻¹ nm⁻²` anywhere in 610–660 nm, central
   differences on the grid actually in use. (The paper prints the threshold's
   unit as sr⁻¹ nm⁻¹; a second derivative is per-nm², and the code comments say
   so.) *Claude Fun change:* the threshold was set by Lange on a 2 nm grid, and a
   central-difference second derivative is not grid-invariant (its noise scales
   as 1/h²), so the filter is evaluated on a **temporary 2 nm linear resample**
   (the Step P4 utility) — interpolate-then-QC, exactly as Lange — and only the
   resulting keep/drop flag is carried forward. The model never sees the
   resampled spectrum.

#### Step P4 — resample to the MOANA grid (QC and baseline only)

Linear interpolation from the 141-band 3.5 nm grid to 414–660 @ 2 nm
(124 bands). In Claude Fun this is used only (a) inside the Step P3 noise
filter, (b) by the MOANA baseline (S4.4), and (c) by the resolution-robustness
test (S4.5). Claude Fun's model input stays on the native grid. The resampler is
a shared utility with `epft_up.moana` — one implementation, one set of tests.

#### Step P5 — matchup and binning

Truth table: `AMT24_JR20140922_AFC_Dataset.csv` — 814 CTD-bottle samples,
68 casts, 25 Sep–1 Nov 2014; taxa arrive as BODC parameter codes whose mapping to
Pro/Syn/picoeukaryotes is resolved from the deposit's own metadata inside
`io.py`, with the mapping asserted in tests — not hard-coded silently. Expected
mapping (BODC series 2009640, AMT24 AFC): **`P700A90Z` = *Synechococcus*,
`P701A90Z` = *Prochlorococcus***, `PYEUA00A` = picoeukaryotes (< 3 µm). Note the
non-obvious order: 700 is Syn, 701 is Pro.

File facts the AFC reader must respect (checked on all four cruises):

- Column order differs between cruises (AMT23 has no `Bot_Ref`; AMT28 adds
  bacterial parameters). Map columns by header code, never by position. Every
  parameter column is followed by its own `QV:BODC` flag column, so the flag
  columns share one name and are paired by position relative to their
  parameter.
- Time is `dd/mm/yyyy hh:mm` GMT and is the **cast start**, not the bottle time
  (see "Sample time" below).
- AMT23 abundances are fractional; AMT24/25/28 are rounded to whole cells mL⁻¹.
- No `<` (below-detection) qualifier appears in any file. Below-detection is
  represented by **zero**; `N` marks nulls.
- Bottle flags other than 0 occur (codes 3, 4, 5, 6, 9: closure failure, firing
  order, leak, mis-seated seals, open vent). Samples with a non-zero bottle flag
  are excluded.

- **Depth cut (Q&A #33, confirmed):** `depth ≤ 10 m`, shallowest bottle per
  station; both window and rule remain parameters, but these are the defaults
  and the values used for every reported result.
- **Daylight:** pre-dawn casts have no radiometry within the window and drop out
  at matchup (expected ≈ half the stations, A1.1). The attrition table reports
  them as a separate line ("no daylight radiometry"), not as a QC failure.
- **Sample time.** The AFC time is the cast start; the surface bottle closes at
  the end of the upcast. Against the cruise report's time-on-deck, the offset is
  0.72 h median (0.67–0.78 h, 16–84 %; two outlier casts). The FCM surface
  sample time is therefore **AFC time + 45 min**, and the binning window below
  is centred there (a parameter, recorded in provenance).
- **Binning (Q&A #32):** for each FCM sample, take the **median** of screened
  Rrs spectra within **±15 min**, per band; keep the 16–84 % spread as a
  per-band uncertainty and the n-in-bin as a weight/QC field. Window and
  estimator are parameters. *Claude Fun additions:* σ_bin(λ) = (p84 − p16)/2
  per band, combined with the floor in S1.3; the indices of the member 1-min
  spectra are stored so training can sample individual spectra (S3.4).
- **Lange-strict mode:** Lange matched by *exact date-hour-minute* to the
  1-min-selected spectrum. For the Tables 1–2 reproduction we support
  `window=0` (nearest 1-min spectrum) alongside our robust default, so the
  reproduction is apples-to-apples while our own training uses the sturdier
  estimator. With `window=0` there is no bin spread, so σ_Rrs is the S1.3 floor
  alone.
- **SST (Q&A #34, confirmed):** primary = `uway_sst` from the Jordan netCDF,
  linearly interpolated to the bin's mid-time; the HSAS ancillary SST column is
  a cross-check only (it is corrupt early in the cruise). The pipeline computes
  and stores both, plus their difference as a QC diagnostic.
- **Qualifier flags and detection limits (settled from the AFC files).** No
  numeric DL is published, but the files encode it. Abundances are event counts
  divided by the analysed volume V, so one event is the smallest non-zero
  abundance and sets the DL. AMT23's fractional values show the step directly:
  single-event values cluster at 1.31–1.40 cells mL⁻¹ (median 1.37). For the
  rounded files, a likelihood fit of `round(k · step)` to all values below
  20 cells mL⁻¹ recovers the step; the signature is that value 2 never occurs on
  AMT24 or AMT25 while 1 and 3 are common, exactly as rounding multiples of
  ≈ 1.37 predicts.

  | cruise | step = DL (cells mL⁻¹) | V (mL) | evidence |
  |---|---|---|---|
  | AMT23 | 1.37 (per-sample 1.31–1.40) | 0.73 | fractional values, direct |
  | AMT24 | 1.38 | 0.72 | fit; Δlog L ≈ 11 vs step = 1 |
  | AMT25 | 1.29–1.40 (two near-equal fits) | 0.72–0.78 | fit; Δlog L ≈ 6 vs step = 1 |
  | AMT28 | 0.67 | ≈ 1.5 | fit; Δlog L ≈ 6 vs step = 1; lower confidence |

  V ≈ 0.73 mL corresponds to about 12 min at the FACSort HI flow rate
  (60 µL min⁻¹). The reader stores these values in `DEFAULT_PIPELINE` and
  re-runs the fit as a regression test. Rules:
  1. Zero → left-censored at DL (S2.2). `N` → missing. Non-zero bottle flag →
     excluded.
  2. Counts `n = round(abundance / step)` feed the counting-noise term (S2.2).
  3. Censoring is active: among AMT24 daylight surface samples, 5 have Pro = 0
     (the high-latitude ends of the transect); among the matched transfer
     samples, 1 on AMT23 and 1 on AMT28. Syn and Peuk have no zeros in either
     set.
  4. AMT28's V is the least certain and affects one matched sample; it is a
     low-priority item on the PML follow-up list
     (`requests/PML_follow_up.md`).

**Underway samples:** the BODC deposit is CTD-bottle-only, while Lange's
training set (n = 73–78) also used the ~30-minute **underway** FCM samples —
the very samples the paper shows are what make *Synechococcus* retrievable
(CTD-only retraining degraded Syn MAE 1.27→1.37). These samples are now
available and are added by the S1.10 amendment, so Lange's combined rows
become the like-for-like comparison and the CTD-only rows (their Table 2
sensitivity) pair with our CTD-only ablation (S3.5).

### S1.3 Rrs uncertainty σ_Rrs

Stage 1 writes the final σ_Rrs (A4.1), so later stages never apply the floor themselves:

`σ_Rrs(λ) = max( σ_bin(λ), σ_floor(λ) )`,
`σ_floor(λ) = sqrt( (f_rel·Rrs(λ))² + σ_abs² )`, with
**f_rel = 0.027** and **σ_abs = 8.2×10⁻⁵ sr⁻¹**.

- Source: a robust fit of this two-term model to the per-band Rrs
  uncertainties in the Brewin et al. 2023 compilation (PML HyperSAS,
  AMT23/25/26/28; 101 stations × 151 bands, 400–700 nm @ 2 nm, after
  converting the file's signed percentages to absolute values). The two terms
  describe the data across the spectrum: median absolute uncertainty is
  ≈ 2.9×10⁻⁴ sr⁻¹ at 400–420 nm (relative term dominant, ≈ 3 %) and levels off
  at ≈ 7.6–7.9×10⁻⁵ sr⁻¹ from 600 nm onward (absolute term dominant, where
  Rrs ≈ 1–3×10⁻⁴ sr⁻¹). Per-cruise red-band medians range 6.2–9.0×10⁻⁵ sr⁻¹.
  The fit's log-residual scatter is about ±0.65 (16–84 %), so individual
  stations vary by roughly a factor of two around the floor.
- Why these values: σ is a model input, so the training spectra (AMT24) and
  the transfer-test spectra (AMT23/25/28, which carry these Brewin
  uncertainties, S1.5) must have σ on the same scale. A floor fitted to the
  transfer data guarantees that. Lin et al. 2022 report larger clear-sky
  averages for continuous HyperSAS measurements on AMT28 (≈ 6 % below 490 nm,
  ≈ 12 % above 550 nm). Above 550 nm most of that is the absolute term divided
  by small Rrs, which the two-term model represents explicitly; the blue-band
  difference (≈ 3 % here vs ≈ 6 %) is not resolved by the files at hand, and
  σ_bin exceeds the floor whenever conditions are worse.
- The max (not a quadrature sum) with σ_bin avoids double counting, because
  the bin spread already samples environmental variability.
- Diagnostic only: the pipeline also computes the robust spread
  (1.4826 × MAD) of glint-corrected AMT24 Rrs over 750–796 nm, where
  Lw ≈ 0 in open-ocean water. If it differs from 8.2×10⁻⁵ sr⁻¹ by more than a
  factor of two, stop and report at the Stage 1 checkpoint (S1.8).
- Sanity check: the Step P2 cross-check channel (provider fixed-ρ Rrs minus
  our fitted Rrs) gives an independent measure of how much of the uncertainty
  comes from the glint correction; report its per-band spread next to
  σ_floor.

### S1.4 SST

AMT24: `uway_sst` from the Jordan netCDF, as in Step P5. Store both SST sources and their difference.

For AMT23/25/28 (S1.5), SST is the Brewin column `Temperature above Secchi
depth [degC]` (valid for all 101 usable stations; CTD profiler for 97,
underway for 4). This is a near-surface layer mean rather than underway SST,
a known source difference that is recorded per sample. If the Jordan et al.
netCDFs for those cruises are added later (the Jordan compilation spans
AMT19 and AMT22–29), switch to their `uway_sst` for consistency with training.

### S1.5 Transfer set (AMT23/25/28)

Labels: the three BODC AFC files (A6), through the same Step P5 rules (≤10 m,
shallowest bottle, qualifier flags, DL inference per cruise).

Radiometry: the Brewin et al. 2023 compilation. Its contents, read from the file:

- 127 rows, one optics station per day near local solar noon (solar time
  8.4–12.7 h, median 11.2 h), from AMT23 (25 rows), AMT25 (35), AMT26 (37) and
  AMT28 (30). **There are no AMT24 rows**, so no same-cruise cross-check against
  our pipeline is possible. AMT26 has no AFC file and is unused unless one is
  added.
- Rrs on a 400–700 nm, 2 nm grid (151 bands), in two versions: BRDF-corrected
  (Lee et al. 2011) and uncorrected. **Use the uncorrected columns**
  (`Rrs(λ) [1/sr]`): the AMT24 pipeline applies no BRDF correction, and mixing
  the two would add a systematic shift. The 2 nm grid differs from AMT24's
  3.5 nm grid, so the transfer test is also a real-data grid change.
- Per-band uncertainty `Rrs(λ) Uncertainty [%]`, relative and signed (negative
  where Rrs < 0, and very large where Rrs ≈ 0). Convert to absolute,
  `σ_file(λ) = |U(λ)/100 · Rrs(λ)|`, then `σ_Rrs = max(σ_file, σ_floor)`,
  mirroring training. Where U is missing, σ_floor alone.
- Missing-value sentinel −999 for both Rrs and uncertainty. Rows are
  all-or-nothing: 101 rows have all 151 bands, 26 have none. Usable rows on the
  transfer cruises: AMT23 21, AMT25 26, AMT28 25, so **at most 72 transfer
  samples** before the FCM matchup.
- Six usable transfer rows (AMT25 1, AMT28 5) have small negative red Rrs
  (down to about −2.7×10⁻⁴ sr⁻¹). Step P3 QC (no negative Rrs in 400–700 nm;
  second-derivative filter, native to this 2 nm grid) is applied exactly as for
  AMT24, with its attrition reported.
- Ancillary QC columns (visual cloud index, visual glint index, pitch and roll
  standard deviation, Li(750)/Es(750)) are carried through for stratified
  reporting, not used as filters.
- SST: see S1.4.

Matchup: each Brewin row is paired with the shallowest ≤10 m AFC sample
(sample time = AFC time + 45 min, Step P5) from a CTD cast within
|Δt| ≤ 1.5 h and ≤ 10 km (the ship is on station for the noon optics and CTD
work); if several casts qualify, take the nearest in time. Δt and distance are
stored per pair, and the attrition (Brewin rows → QC → matched) is reported per
cruise.

Result (settled from the files): every usable Brewin row but one per cruise
matches a distinct cast, with |Δt| ≤ 1.4 h and distance ≤ 5.6 km, and the counts
are identical for windows from ±1.5 h to ±6 h:

| cruise | usable Brewin rows | matched | negative red Rrs (fail Step P3) | after negative-Rrs QC |
|---|---|---|---|---|
| AMT23 | 21 | 20 | 0 | 20 |
| AMT25 | 26 | 25 | 1 | 24 |
| AMT28 | 25 | 24 | 5 | 19 |
| **total** | 72 | **69** | 6 | **63** |

The second-derivative filter may remove a few more; its attrition is reported. σ_Rrs for this set follows the rule above (`max(σ_file, σ_floor)`), and SST follows S1.4.

### S1.6 Outputs

The files are listed in A4.1. Contents: the screened
1-min Rrs stream (with per-step QC flags, ρ_sky, L_NIR), and the matched
training matrix (spectra × 141 native bands with σ_Rrs, member
spectra, FCM counts with qualifier flags, censoring flags and DLs, SST,
station metadata, provenance). Every pipeline step records counts in/out, so the
attrition table (raw → tilt → geometry → glint-selected → QC → matched, with the
daylight drop-out on its own line) is a standard output — that table is the
first thing to compare against Lange's n. The run also records the NIR-residual σ_abs
diagnostic (S1.3) and the inferred V and DL per taxon (Step P5).

### S1.7 Tests (`tests/test_cf_data.py`)

- Pipeline: `.sav` column layout and wavelength axis; BODC code → taxon mapping
  equals the expected table in Step P5 (`P700A90Z` → Syn, `P701A90Z` → Pro,
  `PYEUA00A` → Peuk); qualifier flags parsed into censored/missing; V recovered
  from synthetic quantised counts, and the fallback triggered on unquantised
  ones; tilt formula; Δϕ convention check; L1 glint fit recovers known ρ_sky,
  L_NIR on synthetic spectra and respects bounds; second-derivative filter on a
  synthetic noisy spectrum; median/16–84 % binning; σ_floor formula and the
  max with σ_bin; σ_abs diagnostic on synthetic NIR residuals; attrition counts
  non-increasing step to step, with the daylight line present.
- AFC reader: header-based mapping on all four cruises (including the paired
  `QV:BODC` columns); non-zero bottle flags excluded; `N` → missing; zero →
  censored; on the real files (`$OS_COLOR`-gated), the step fit reproduces the
  Step P5 table (1.37 / 1.38 / 1.29–1.40 / 0.67) and the AMT24 daylight count
  (35 daylight, 33 on radiometry days).
- Brewin reader: −999 → missing for Rrs and uncertainty; signed % uncertainty
  converted to absolute; the uncorrected (not BRDF-corrected) Rrs columns
  selected; on the real file (`$OS_COLOR`-gated), 101 full-spectrum rows with
  21/26/29/25 for AMT23/25/26/28; the σ_floor fit reproduces f_rel ≈ 0.027 and
  σ_abs ≈ 8.2×10⁻⁵ sr⁻¹.

- Contract: `check_contract` passes on both written datasets and fails on a
  dataset with a missing variable, wrong units attribute or wrong dims.

### S1.8 Steps, checkpoints and verification plots

Work in this order. Each ⏸ is a stop for Billy's review.

| step | build | plots (what a correct result looks like) |
|---|---|---|
| 1 | `contract.py`; AFC reader and DL fit (Step P5 rules) | **DL fingerprint**: histogram of reported values below 20 cells mL⁻¹ per cruise with the fitted `round(k·step)` positions marked — observed values sit on the marks; value 2 absent on AMT24/25. **Labels vs latitude** (log10, censored points marked): Pro high in the subtropics and tropics and censored at the high-latitude ends; Syn and Peuk present throughout. ⏸ |
| 2 | `.sav` reader (Step P0) | **Daily coverage**: spectra per day, with DOY 267, 273, 298 empty. **One raw example** of Lt, Li, Es against wavelength: smooth, positive, Es much larger than Lt and Li. ⏸ |
| 3 | Step P1 geometry screening | **Histograms** of tilt, solar zenith and \|Δϕ\| with the thresholds drawn; **Δϕ convention check** for a few clear days (file Δϕ against Δϕ computed from azimuth and heading) — points on the 1:1 line, or on the sign-flipped line, which then fixes the convention. ⏸ |
| 4 | Step P2 glint selection and correction | **ρ_sky and L_NIR histograms**: no pile-up at the bounds (a pile-up flags bad intervals). **Before/after example spectra**: corrected Rrs near zero over 750–800 nm and positive in the blue. **Provider minus our Rrs**: smooth in wavelength; spiky differences mean a bug. ⏸ |
| 5 | Step P3 QC and the Step P4 resampler | **Second-derivative distribution** over 610–660 nm with the threshold: most spectra below it. **Rejected examples**, one per QC rule, showing why each failed. **σ_abs diagnostic** histogram (NIR residuals) with 8.2×10⁻⁵ sr⁻¹ marked: median within a factor of two (otherwise stop). ⏸ |
| 6 | SST readers (S1.4) | **SST along the cruise**: `uway_sst` and the HSAS column against time — smooth, warmest in the tropics, the two agreeing except early in the cruise (DOY 266). **Difference histogram** after DOY 266. ⏸ |
| 7 | Step P5 matchup, binning, σ_Rrs (S1.3), member spectra | **Attrition bar chart**: monotone decreasing, daylight drop on its own bar, matched AMT24 ≤ 33. **Cruise map** with matched stations. **Matched spectra coloured by latitude** with σ bands: blue-peaked in the gyres, flatter and greener at high latitudes. **n-in-bin histogram**. **σ_bin against σ_floor** per band. ⏸ |
| 8 | Transfer set (S1.5) | **Δt and distance histograms** (all within 1.4 h and 5.6 km). **Transfer spectra** by cruise. **σ_file against σ_floor**. Attrition table matching S1.5. ⏸ |
| 9 | Write the files, run `check_contract`, write the stage report | Summary table of the written datasets (samples, bands, censored counts). ⏸ |

### S1.9 Done criteria

- All of `test_cf_data.py` passes; both datasets pass `check_contract`.
- These numbers are reproduced, or every difference is explained to Billy:
  the DL table (Step P5); AMT24 daylight surface samples 35, of which 33 on
  radiometry days; Brewin 101 full-spectrum rows; transfer matched 69 (63 after
  the negative-Rrs screen); σ floor fit f_rel ≈ 0.027, σ_abs ≈ 8.2×10⁻⁵ sr⁻¹.
- Every plot in S1.8 signed off by Billy; stage report written.

### S1.10 Amendment: underway FCM samples

Run in a **new Stage 1 chat**, after Stages 1 and 2 and before Stage 3. Read
§0, Part A, S1 and the Stage 1 report. Extend the Stage 1 modules; do not
rewrite what already works, and keep every existing test passing.

**Goal.** Add the AMT24 underway FCM samples to the training set the way
Lange et al. 2020 did for MOANA: each underway sample is one more label,
matched to the radiometry with the same rules as the CTD samples, giving one
combined `amt24_matched.nc`.

**Rules** (the Step P5 rules, with these differences):

1. **Reader** (`io.read_underway_fcm`). Map columns by header, never by
   position, as for the AFC files. The file's format is not yet known: at
   step U1, report the columns, units (BODC files use cells mL⁻¹; others may
   not), the meaning of the time stamp (sample collection or analysis time),
   intake depth if given, qualifier flags, and the taxon mapping. Ask Billy
   about anything the file does not settle.
2. **Taxa.** Same three: Pro, Syn, picoeukaryotes. If the file defines
   picoeukaryotes differently from the CTD data (for example a different size
   cut), stop and ask.
3. **Depth.** Underway samples come from the ship's seawater intake and count
   as surface samples. No depth cut; record the intake depth in provenance if
   the file gives it.
4. **Sample time.** The underway time stamp is the sample time if U1 confirms
   it is the collection time. There is no +45 min offset; that offset applies
   only to CTD casts.
5. **Detection limits.** Fit the one-event step separately for the underway
   samples (the analysed volume can differ from the CTD protocol), with the
   same method and null test as Stage 1. Same zero → censored rule and
   same fallback.
6. **Daylight, radiometry, binning, σ_Rrs, SST.** Identical to the CTD
   samples: solar 09:00–17:00, days with radiometry, median of screened 1-min
   spectra within ±15 min of the sample time, the Stage 1 σ_Rrs rule, Jordan
   `uway_sst` with the HSAS fallback. Lange-strict mode (`window=0`) applies
   in the same way.
7. **Overlap with CTD samples.** An underway sample whose ±15 min window
   overlaps a CTD sample's window measures the same water from the same
   spectra. Keep both labels (as Lange did), but give them the same `group`
   (rule 8). Flag such pairs (`overlaps_ctd`) and report their count.
8. **Groups.** Consecutive underway samples ~30 min apart are about 10 km
   apart and strongly autocorrelated, so they must not land on opposite sides
   of a fold. `group` = the AMT24 **solar day**: every sample (CTD or
   underway) whose sample time falls on the same solar date shares a group.
   On a meridional transect one daylight period covers a few degrees of
   latitude, so this keeps neighbouring samples together without merging
   distant water.
9. **Transfer set unchanged.** The Brewin rows are station-based, so the
   transfer set stays CTD-only. Underway samples from AMT23/25/28 are not used.

**Contract.** Add `sample_type` and `group` to `amt24_matched.nc` and
`transfer_amt23_25_28.nc` (transfer: `ctd`, group = station), and write with
`check_contract(ds, require_groups=True)`. Add `overlaps_ctd` as an extra
variable. The default `check_contract` behaviour stays unchanged (A4.1).

**Steps, checkpoints and verification plots**

| step | build | plots (what a correct result looks like) |
|---|---|---|
| U1 | Underway reader and DL fit | **File summary** (columns, units, time meaning, taxa) for Billy's review. **Sampling times** against solar time and date: roughly every 30 min, with the daylight window drawn. **DL fingerprint** for underway values, as in step 1. **Labels vs latitude**, underway and CTD together: the same latitudinal pattern, underway filling the gaps between stations. ⏸ |
| U2 | Matchup and binning for underway samples | **Attrition by sample type** (underway: all → daylight → radiometry day → spectra pass screens → SST), with the CTD bars from Stage 1 alongside, unchanged. **\|Δϕ\| at underway sample times**: mostly inside 50–170° while steaming. **n-in-bin** for underway bins. ⏸ |
| U3 | CTD–underway consistency | **CTD vs underway abundance** for pairs within ±30 min at the same station, per taxon on log axes: points near 1:1, any offset reported. **Matched spectra coloured by latitude**, marked by sample type: no visible difference between types at the same latitude. ⏸ |
| U4 | Groups, combined file, contract | **Samples per group** (histogram) and **groups along latitude**. Combined dataset summary by sample type (samples, censored counts, overlaps). `check_contract(ds, require_groups=True)` passes on both files. ⏸ |
| U5 | Stage 1 report addendum | ⏸ |

**Tests** (added to `tests/test_cf_data.py`): reader header mapping on the
real file (`$OS_COLOR`-gated); no +45 min offset applied to underway times;
underway step fit runs separately from the CTD fit; every sample has a
`group` and same-solar-day samples share it; `overlaps_ctd` flags exactly the
overlapping windows; the CTD part of `amt24_matched.nc` is identical to the
Stage 1 file (same 26 samples, same values).

**Done criteria.** All Stage 1 tests and the new ones pass; the CTD numbers of
the Stage 1 report are reproduced exactly; the underway attrition table and DL
are in the addendum; Billy has signed off every U-plot. Record in the
addendum the combined n, the underway n, the number of groups and the number
of CTD-overlap pairs.

## Stage 2 — Model

### S2.1 Goal, scope and ownership

Build the model and everything needed to use it — tokenisation, encoder,
Bayesian head, joint covariance, loss, prediction, attribution methods and the
counter-binning baseline — and prove it works on **synthetic data with known
answers** (S2.9). Stage 2 does not need the real data: it uses only the A4.1
schema. Owns `algorithm.py`, `attribution.py`, `synthetic.py`,
`scripts/stage2_plots.py`, `tests/test_cf_model.py`, `tests/cf_helpers.py`.
The full trainer (folds, augmentation, schedules) belongs to Stage 3; Stage 2
uses only a minimal fit loop in `cf_helpers.py` for its tests.

### S2.2 Model input

**Wavelength range.**

Default 400–700 nm: the native bands 400.5–698.0 nm (86 bands). Reasons: Step P3
guarantees non-negative Rrs only there; 750–800 nm is consumed by the glint fit
(Lw ≈ 0 there by construction, so it carries glint-correction residuals rather
than water signal); the UV end is the least reliable part of above-water
radiometry. The range is a config parameter; 414–660 nm is run as an ablation
for MOANA parity.

**Tokens.** Each band becomes one token. σ_Rrs arrives final from the dataset
(S1.3). Per-token features:

- `r = Rrs / s_R`, where `s_R` is a single global scalar (training-fold median
  Rrs over all bands and samples, supplied by the caller through
  `standardisation`). **Do not normalise per spectrum**: absolute magnitude
  carries biomass information.
- `u = σ_Rrs / s_R`.

- λ encoding: Fourier features `sin(2π(λ−300 nm)/P_k)`, `cos(…)` for 16
  log-spaced periods `P_k` from 5 nm to 500 nm (32 features). Continuous in λ,
  so any grid is valid input.

A spectrum is a variable-length set of tokens; batches are padded with an
attention mask. Nothing in the model depends on the number of bands or their
order.

**SST.**

SST is an input (decision 2026-10-30). It enters as a single global feature:
`uway_sst` in °C, z-scored with training-fold statistics, concatenated to the
pooled encoder output `h` before the Bayesian head (S2.3). Linear °C rather than
MOANA's log10(SST) keeps the input defined at SST ≤ 0 °C in later global data;
the head can learn any needed nonlinearity. An SST-off run is kept as an
ablation (S4.4), and S4.3 measures how much the model relies on SST.

**Labels.**

`y_k = log10(cells mL⁻¹)` for k ∈ {Pro, Syn, Peuk}, z-scored per taxon using
training-fold statistics. How censored and missing taxa enter the joint likelihood is specified in S2.4.

Counting noise: V is recovered for all four cruises (Step P5), so each label has a
Poisson counting uncertainty `σ_count = 0.434/√n` in log10, with
`n = abundance × V` events. It is added to the diagonal of the predicted covariance
inside the NLL (`Σ_eff = Σ + diag(σ_count²)`), so the model's Σ describes
retrieval uncertainty rather than counting noise. The term matters only near the DL: at
100 cells mL⁻¹ (≈ 73 events) it is ≈ 0.05 dex.

### S2.3 Architecture

**Set encoder (deterministic).**

Token MLP (features → 64) → 2 transformer encoder blocks (d = 64, 4 heads,
feed-forward 128, pre-LayerNorm, dropout 0.1, masked attention) → attention
pooling (one learned seed query attending over the tokens) → pooled vector
`h ∈ ℝ⁶⁴`. No positional encoding beyond the λ features, so the encoder is
permutation-invariant by construction. The standardised SST is concatenated to
`h` (S2.2).

**Bayesian head.**

Two variational dense layers (64 units, GELU) and a variational output layer,
each with a mean-field Gaussian posterior over weights and biases, sampled with
Flipout or the local reparameterisation trick. The output layer gives the mean and
covariance of the three taxa:

- `μ_k` and `σ_k = softplus(s_k) + σ_min` (σ_min = 0.01 in standardised units,
  config), k ∈ {Pro, Syn, Peuk};
- a 3×3 correlation matrix R, built from three canonical partial correlations
  `ρ₁₂ = tanh(z₁)`, `ρ₁₃ = tanh(z₂)`, `ρ₂₃|₁ = tanh(z₃)`, which guarantees a valid
  (positive-definite) R for any z;
- `Σ = D R D` with `D = diag(σ_k)`.

`DEFAULT_MODEL["corr_mode"]` sets where z comes from:

- `"shared"` (**default this phase**): z is three variational parameters of
  the output layer with no input dependence. Each sample has its own σ_k, but
  the correlation structure is global. Three extra parameters are what ~33
  training labels can constrain.
- `"input"`: z is predicted per sample (3 more outputs), so correlations can
  vary with water type. Run as an ablation now; the candidate default for the
  next phase, when labels increase (C3).
- `"diag"`: R = I. Ablation, and the independent-taxa reference.

Reported products are the marginals (μ_k, σ_k = √Σ_kk) plus R.

The encoder is deterministic because variational attention is costly and
unstable at this data size; consequence: epistemic uncertainty from encoder
weights is not captured. A cheap option is MC dropout in the encoder at
prediction time (config flag, off by default).

### S2.4 Loss

The training objective is the negative ELBO:

`L = (1/N) Σᵢ NLLᵢ + (β/N) · KL( q(w) ‖ p(w) )`

- `NLLᵢ`: the multivariate Gaussian NLL of the label vector under
  `N(μ, Σ_eff)` in standardised log space, with one weight sample per step.
  - Missing taxa: marginalise by dropping their rows and columns of μ and Σ.
  - Censored taxa (below DL): for observed set O and censored set C,
    `NLLᵢ = −log N(y_O; μ_O, Σ_OO) − log P(y_C < log10 DL_C | y_O)`, where the
    conditional is Gaussian with mean `μ_C + Σ_CO Σ_OO⁻¹ (y_O − μ_O)` and
    covariance `Σ_CC − Σ_CO Σ_OO⁻¹ Σ_OC`. With one censored taxon (the only
    case in the current data, always Pro, Step P5) the last term is a
    univariate Φ. Samples with two or more censored taxa do not occur in the
    AMT24 or transfer sets; the code excludes them and counts them in the
    attrition table rather than approximating a bivariate CDF.
  - With `corr_mode="diag"` this reduces exactly to the sum of independent
    per-taxon terms.
- The KL is between the variational posterior over **head weights** `q(w)` and
  a **weight prior** `p(w) = N(0, σ_w² I)`, σ_w = 1. There is no prior on the
  cell counts (decision 2026-10-30).
- `N` is the number of **independent labels** in the training fold, not the
  number of augmented spectra. Replicating spectra (S3.4) adds no independent
  information; dividing the KL by the replicated count would make the
  posterior overconfident.
- `β = 1`, with optional linear warm-up over the first 10 % of epochs.

### S2.5 Prediction and loading

T = 200 weight samples → `(μ_t, Σ_t)`. Report, in log10 units: predictive
mean `mean(μ_t)`, aleatoric covariance `mean(Σ_t)`, epistemic covariance
`cov(μ_t)`, and total covariance (their sum). From the total covariance, report
per-taxon σ_k (the MOANA-comparable product) and the correlation matrix.
Output is an `xarray.Dataset`.

Public functions: `build_model(config)`, `predict(model, ds, standardisation,
T)` returning the A4.2 prediction dataset, `save_model(model, run_dir)` and
`load_model(run_dir)`.

### S2.6 Implementation notes

TensorFlow with Keras 3. Custom Keras layers must subclass `keras.layers.Layer`;
this is the one permitted exception to "methods, not classes" (A5). Implement
the variational dense layer directly (~50 lines) rather than depending on
`tfp.layers`, which is built for Keras 2 (`tf_keras`). All architecture
hyperparameters live in `DEFAULT_MODEL` in `algorithm.py`.

### S2.7 Attribution methods (`attribution.py`)

Stage 2 implements and tests the methods on synthetic data; Stage 4 applies them to real data (S4.7).

Methods:

1. **Band-window occlusion (primary).** Delete all tokens inside a sliding
   window (10 nm wide, 5 nm step, across the model's range) and record Δμ_k,
   Δσ_k and, where labels exist, ΔNLL. Because the encoder is a set model trained
   with band dropout (S3.4), deleting tokens is an in-distribution perturbation
   with no arbitrary fill value. Maps from different grids (AMT24 3.5 nm, Brewin
   2 nm, PACE 1.25/2.5 nm) land on the same window axis.
2. **Integrated gradients (secondary).** Per-token attribution of μ_k with
   respect to `r` (S2.2), from a baseline equal to the training-fold mean
   spectrum on the same λ grid, 64 integration steps. Check completeness: the
   attributions sum to μ(x) − μ(baseline) within 1 %. Divide by the local band
   spacing so maps from different grids are per-nm densities.
3. **Attention weights are not attribution.** The pooling weights are reported
   as a diagnostic only; a large attention weight is not evidence of influence.

### S2.8 Counter-binning baseline model

A non-attention baseline for Stage 4's ablations: spectra interpolated to a
fixed fine grid over the model range, σ inflated by Billy's counter-binning
factor, fed to an MLP with the same Bayesian head and loss. Ask Billy for the
exact counter-binning definition at step 6 of S2.11; do not invent it.

### S2.9 Synthetic data (`synthetic.py`)

`make_synthetic(n, seed, config=DEFAULT_SYNTH)` returns a dataset in the A4.1
schema whose labels depend on the spectra in known ways, so every model
property can be checked against a right answer. Defaults:

- **Grid**: per sample, regular spacing drawn from {2, 2.5, 3.5, 5} nm over
  400–700 nm, then 0–30 % of bands dropped at random.
- **Spectrum** (evaluated on the continuous function, then sampled on the
  grid): background `c·exp(−(λ−400)/L)` with c ∈ [2, 10]×10⁻³ sr⁻¹ and
  L ∈ [60, 200] nm; plus a bump `g·exp(−(λ−λ_g)²/(2·30²))` with
  g ∈ [0, 2]×10⁻³ sr⁻¹ and λ_g ∈ [480, 570] nm; multiplied by a narrow dip
  `1 − d·exp(−(λ−545)²/(2·8.5²))` with d ∈ [0, 0.3]; plus noise ε·σ_floor.
- **σ_Rrs**: the σ_floor formula of S1.3. **SST**: uniform 5–30 °C.
- **Labels** (log10 cells mL⁻¹), from noise-free quantities:
  - Pro = 4.5 + 1.0·log10(Rrs(443)/Rrs(555)) + 0.04·(SST − 20) — a broad
    band ratio plus SST;
  - Syn = 3.0 + 4.0·d — depends **only** on the dip near 545 nm;
  - Peuk = 2.5 + 0.5·log10(c / 10⁻³) — depends on overall brightness, so a
    model that normalised each spectrum would fail it.
- **Noise**: joint Gaussian with σ = 0.15 dex per taxon and correlations
  ρ(Pro, Syn) = 0.5, ρ(Pro, Peuk) = −0.3, ρ(Syn, Peuk) = 0.2.
- **Censoring**: Pro below its 5th percentile is set to 0 and flagged censored,
  with `dl` at that threshold; `n_events` NaN.
- Default sizes: 2000 training and 500 test samples, fixed seeds.

### S2.10 Tests (`tests/test_cf_model.py`)

- Model: output invariant to token permutation; accepts variable band counts in
  one padded batch; `σ_k > 0`; R positive-definite for random z (including
  extreme values); the marginal of the joint Gaussian equals the univariate
  per-taxon distribution; with `corr_mode="diag"` the joint NLL equals the sum
  of univariate NLLs; the censored conditional term matches numerical
  integration; missing-taxon marginalisation; counting noise added to the
  diagonal only when enabled; KL scaled by
  independent-label N; predictive covariance decomposition sums correctly; loss
  decreases on a tiny synthetic dataset; fixed seed reproduces outputs.

- Attribution: occlusion with an empty window changes nothing; integrated
  gradients satisfy completeness within 1 %; on a toy model with a known
  single-band dependence, both methods put their mass on that band.
- Synthetic data: passes `check_contract`; labels reproduce the formulas of
  S2.9 when noise is off; censoring fraction 5 %.

### S2.11 Steps, checkpoints and verification plots

| step | build | plots (what a correct result looks like) |
|---|---|---|
| 1 | `synthetic.py` | **Example spectra** on different grids, with the 545 nm dip visible when d is large. **Label histograms** and the **true correlation matrix**. ⏸ |
| 2 | Tokenisation and λ encoding | **Fourier features** against wavelength (smooth sinusoids, periods 5–500 nm). **Token feature matrix** for one spectrum, before and after padding. ⏸ |
| 3 | Encoder, head, covariance construction | **Architecture diagram** with tensor shapes at each block and parameter counts per block. **Random-z correlation matrices**: all positive-definite. Permutation and variable-length tests passing. ⏸ |
| 4 | Loss (joint NLL, censoring, missing taxa, counting noise, KL) | **Censored term against μ**: model value and numerical integration on top of each other. **NLL for diag mode** equal to the sum of univariate NLLs. ⏸ |
| 5 | Prediction; minimal fit on synthetic data (no augmentation) | **Predicted vs true** per taxon on the synthetic test set; **coverage** of 68 % and 95 % intervals; **learned vs true correlation matrix**; **aleatoric σ** against the true 0.15; **epistemic variance** for in-range spectra vs spectra with c × 5 (out of range): larger out of range. ⏸ |
| 6 | Attribution methods; counter-binning model | **Occlusion and integrated-gradient maps** per taxon on the synthetic test set: Syn peaks near 545 nm, Peuk spread over the whole spectrum, Pro around 443 and 555 nm. **Randomised-model maps**: structureless. Counter-binning model runs on synthetic data. ⏸ |
| 7 | Stage report | ⏸ |

### S2.12 Done criteria

On the synthetic test set after the minimal fit:

- RMSE per taxon ≤ 0.18 dex (noise floor 0.15).
- 68 % and 95 % coverage within ±5 percentage points of nominal.
- Learned shared correlations within ±0.1 of the true values.
- Mean aleatoric σ within ±20 % of 0.15.
- Median epistemic variance at least twice as large for out-of-range spectra.
- Syn occlusion maximum in a window within 530–560 nm; integrated-gradient
  completeness within 1 %.
- Permutation invariance to 1×10⁻⁵.
- All of `test_cf_model.py` passes; every plot signed off; stage report
  written.

## Stage 3 — Training

### S3.1 Goal, scope and ownership

Train the Stage 2 model on the Stage 1 data: build folds, fit standardisation
inside each fold, augment, train with the ELBO, and save runs in the A4.2
layout. No metrics beyond a quick held-out look; evaluation is Stage 4. Owns
`train.py`, `scripts/stage3_plots.py`, `tests/test_cf_train.py`.

### S3.2 Folds

Two schemes, both grouped by `group` (A4.1; for AMT24 the solar day, S1.10),
so a fold never separates samples that share water or spectra:

- **LOGO** (leave-one-group-out): hold out one solar day at a time, CTD and
  underway samples together. With CTD samples only it is close to the old
  leave-one-station-out (about one daylight cast per day).
- **Latitude-blocked 5-fold**: contiguous latitude blocks along the transect,
  built from whole groups, because neighbouring days are spatially
  autocorrelated and LOGO overstates skill on unseen water masses.

All fitted statistics (`s_R`, label and SST standardisation) are computed on the
training samples of each fold only, and saved per fold (A4.2). The same folds
are reused by Stage 4 for every model, including MOANA.

### S3.3 Defaults (`DEFAULT_TRAIN`)

Adam, learning rate 1×10⁻³ with cosine decay; batch 16; at most 3000 epochs;
early stopping on inner-fold NLL with patience 200; fixed seeds recorded in
provenance; optional 5-seed ensemble.

The early-stopping inner split is 20 % of the training fold's groups, chosen
at random with a fixed seed. After early stopping picks the epoch count, the
model is refit on the whole training fold for that many epochs.

The `N` in the KL scaling (S2.4) is the number of training samples, CTD and
underway together. Consecutive underway samples are autocorrelated, so this
somewhat overstates the independent information; it is kept as is, and the
LOGO and latitude-blocked folds measure the effect honestly.

### S3.4 Augmentation (each a config flag; on for training, off for evaluation)

- **Replicate sampling:** each epoch, for each label, draw one member 1-min
  spectrum from its ±15 min bin (with σ_Rrs as in S1.3) instead of always using
  the median.
- **Noise:** `Rrs ← Rrs + ε·σ_Rrs`, ε ~ N(0, 1).
- **Spectral degradation** (required for the "any resolution" goal): random
  band dropout (keep fraction ∈ [0.3, 1]); convolution with a Gaussian spectral
  response of FWHM ∈ [3.5, 15] nm and resampling to a random regular grid with
  spacing ∈ [2, 10] nm; σ propagated as `(Σ_j w_j² σ_j²)^½` (band-independent
  errors, which is optimistic, hence the σ floor). Without this, the model only
  ever sees one 86-band grid; the set encoder makes other grids *acceptable*
  but nothing teaches the model to handle them.

### S3.5 Configurations to train

- **Main**: `DEFAULT_MODEL`, all augmentations on; both fold schemes plus
  `final/` on all samples.
- **Ablations**, LOGO only: `corr_mode` = `diag` and `input`; deterministic
  head (no KL); no spectral-degradation augmentation; SST off; 414–660 nm
  range; counter-binning model (S2.8); **CTD-only labels** (underway samples
  dropped from training; evaluated on CTD samples only), which pairs with
  Lange's CTD-only sensitivity rows.

Held-out results of the main run are reported for all samples and split by
`sample_type`.

Each configuration is one run directory with its own `run_id`.

### S3.6 Tests (`tests/test_cf_train.py`)

- Folds: every group held out exactly once per scheme; latitude blocks
  contiguous; no group in both the training and held-out sides; CTD and
  underway samples from the same solar day always on the same side.
- Standardisation is fitted on training samples only (a held-out outlier must
  not change it).
- Augmentation: band dropout keeps the requested fraction; degradation
  preserves a flat spectrum; σ propagation matches `(Σ_j w_j² σ_j²)^½`;
  replicate sampling draws only valid members.
- Trainer: on Stage 2 synthetic data the loss decreases and the saved run
  reloads through `load_model` with identical predictions; fixed seeds
  reproduce the same history.

### S3.7 Steps, checkpoints and verification plots

| step | build | plots (what a correct result looks like) |
|---|---|---|
| 1 | Data loading and per-fold standardisation | **Feature distributions** before and after standardisation (training samples centred near 0, spread near 1). ⏸ |
| 2 | Folds | **Folds on the cruise map and against latitude**, coloured by sample type: each held-out group a single day; latitude blocks contiguous and of similar size. ⏸ |
| 3 | Augmentation | **Original vs augmented spectra** for each augmentation type, with σ bands; degraded spectra smooth and on the new grid. ⏸ |
| 4 | Trainer, first on Stage 2 synthetic data, then one AMT24 fold | **Loss curves** (NLL, KL, total, learning rate): decreasing NLL, KL settling, early stop marked. Synthetic results match Stage 2's minimal fit. ⏸ |
| 5 | All runs of S3.5 | **Loss curves for every fold** (small multiples): no divergence, no fold stopping at the first epochs. **Quick held-out look**: predicted vs observed for the main LOGO run, with error bars — a sanity check, not a metric. ⏸ |
| 6 | Stage report, with the list of `run_id`s | ⏸ |

### S3.8 Done criteria

- All of `test_cf_train.py` passes; every run of S3.5 saved in the A4.2
  layout and reloadable.
- No fold diverged; any fold that stopped very early is explained.
- Every plot signed off; stage report written.

## Stage 4 — Validation

### S4.1 Goal, scope and ownership

Evaluate the Stage 3 runs against baselines on AMT24 and the transfer set,
test resolution robustness, and produce spectral attribution maps. Owns
`validation.py`, `reference/lange2020_tables.csv`, `scripts/stage4_plots.py`,
`tests/test_cf_validation.py`. Uses `epft_up.moana` for the MOANA baselines.

### S4.2 Protocol

`moana_design.md` defines two MOANA validation targets that matter here:
(i) retrain on AMT24 and reproduce Lange Table 1 (hyperspectral, in-situ) as
bias/MAE/R², which is an **in-sample** comparison; with the underway samples
included (S1.10) Lange's combined rows are the like-for-like line and the
CTD-only rows pair with our CTD-only ablation; and (ii) apply the published model to the held-out cruises
AMT23/25/28. In-sample numbers are meaningful for MOANA's few-parameter linear
regressions but not for a flexible network, so Claude Fun is compared in three
ways, in order of weight:

1. **Held-out cruises (primary).** Claude Fun trained on all matched AMT24
   labels vs published MOANA (target ii) and our AMT24-retrained MOANA, all
   evaluated on AMT23/25/28 (S4.6). Everything is out-of-sample for every
   model.
2. **Cross-validation on AMT24, identical folds for all models**: the
   Stage 3 folds (S3.2), read from each run's `folds.json`.
3. **Lange Table 1 (reference only).** Reported next to Claude Fun's
   cross-validated numbers with the explicit note that Lange's are in-sample
   and Claude Fun's are not.

### S4.3 Metrics

Per taxon (from the marginals, so directly comparable with MOANA):


- Point skill: bias, MAE and R² as defined for Lange Table 1, using the same
  implementation as the MOANA reproduction (so the 1.27/1.37 Syn figures are
  comparable), plus RMSE in log10.
- Probabilistic: mean NLL, CRPS, empirical coverage of the 68 % and 95 %
  intervals, PIT histogram, reliability plot; aleatoric/epistemic split.
- SST reliance: permutation importance (shuffle SST across held-out samples,
  report ΔNLL and ΔMAE), alongside the SST-off ablation. Note on reading the
  weights directly: in a variational head, weights on an uninformative input
  revert towards the prior N(0, σ_w²) rather than to zero, which shows up as
  extra epistemic variance. Use these two diagnostics, not weight magnitudes,
  to judge whether SST is used.

Joint (do the correlations help?):

- Joint NLL, and coverage of the 68 % and 95 % joint ellipsoids (squared
  Mahalanobis distance against χ² with 3 degrees of freedom).
- Energy score, the multivariate analogue of CRPS.
- These are compared across `corr_mode` = shared / input / diag (S4.4); per-taxon
  metrics should be nearly unchanged between them, and the joint metrics show
  whether the correlation is real.

### S4.4 Baselines and ablations

1. Climatology null: training-fold mean and standard deviation.
2. `epft_up.moana` retrained on the same folds and the same labels (CTD + underway; also CTD-only, to pair with the CTD-only ablation), using Stage 1's Rrs (Stage 1 report, open question 1).
3. Published MOANA (vendored LUTs) on AMT23/25/28.
4. Lange Table 1 (combined rows) and Table 2 CTD-only rows (reference, S4.2).
5. Ablations (trained in Stage 3, S3.5): `corr_mode` = diag and input (vs shared); deterministic head (no KL); no spectral-degradation
   augmentation; SST off; 414–660 nm range; counter-binning input (spectra
   interpolated to a fine fixed grid with σ inflated by the counter-binning
   factor, into an MLP head), which tests whether the attention encoder earns
   its complexity.

### S4.5 Resolution robustness

Re-run the held-out predictions with inputs degraded to (a) MOANA 414–660 nm @
2 nm, (b) an OCI-like grid (Gaussian 5 nm FWHM, 2.5 nm sampling; replace with
official OCI spectral response functions when wired in), (c) a multispectral
subset (412, 443, 490, 510, 555, 670 nm). Report `|Δμ|/σ_total` relative to the
native-grid prediction and the change in S4.3 skill. Proposed pass criterion:
median `|Δμ|/σ_total < 0.25` for (a) and (b).

### S4.6 Transfer to AMT23/25/28

Use `transfer_amt23_25_28.nc` (built in Stage 1, S1.5) as is. Evaluate the
`final/` model of the main run, published MOANA and the AMT24-retrained MOANA
with the S4.3 metrics, per cruise and pooled, stratified by the Brewin QC
columns where n allows. The transfer spectra are on a 2 nm grid, so this is
also a real-data grid change.

### S4.7 Spectral attribution on real data

Goal: show which wavelengths drive each output (μ_k and σ_k, per taxon), to
tell broad-shape or water-mass proxies apart from localised features such as
pigment bands. All maps are computed on held-out samples only (CV hold-outs,
transfer sets) and averaged over the T weight samples,
so each map carries an uncertainty band.

Methods: those of S2.7, as implemented in Stage 2.

References:

- **MOANA's exact sensitivity**: the Jacobian ∂ŷ_k/∂Rrs(λ) of published and
  retrained MOANA, computed analytically through standardise → project →
  evaluate (`moana_design.md` §3). MOANA standardises each spectrum (subtracts
  its mean, divides by its standard deviation), so it is invariant both to
  scaling the spectrum and to adding a constant to it. Its Jacobian therefore
  satisfies Σ_λ J(λ)·Rrs(λ) = 0 and Σ_λ J(λ) = 0 — two built-in correctness
  checks.
- **Pigment features as a guide, not a criterion**: chlorophyll-a absorption
  near 440 and 675 nm; phycoerythrin absorption in *Synechococcus* around
  495–565 nm.



Sanity checks:

- Model randomisation: maps from a model with re-initialised head weights must
  lose their structure; if they do not, the method is reflecting the input, not
  the model.
- Stability: report the spread of maps across CV folds and seeds. Features that
  do not survive across folds are not interpreted.
- Known answer: run both methods on retrained MOANA itself, treated as a
  black-box model, before applying them to Claude Fun. Integrated gradients
  must recover MOANA's analytic Jacobian (correlation > 0.9 over 414–660 nm).
  Occlusion measures a finite deletion (MOANA interpolates across the gap)
  rather than a derivative, so it must instead place its largest effects in
  the same windows as the Jacobian.



Interpretation limits: a map shows what the model uses, not why. A wavelength
can matter because it tracks a water mass that co-varies with abundance. With at
most 33 AMT24 labels, maps will be noisy; evidence that the network learned
cell-specific spectral features belongs to the next phase. Maps are stratified
by latitude band where n allows.

Outputs: per-taxon maps (mean and fold spread) for μ_k and σ_k, with MOANA's
Jacobian overlaid, as an `xarray.Dataset` plus report figures.

### S4.8 Tests (`tests/test_cf_validation.py`)

- Metrics on known distributions: coverage of a correctly specified Gaussian
  is nominal; CRPS and energy score match closed forms; MAE/bias/R² match the
  MOANA reproduction's implementation on the same inputs.
- The analytic MOANA Jacobian matches finite differences and satisfies
  Σ_λ J(λ)·Rrs(λ) = 0 and Σ_λ J(λ) = 0.
- Baselines: climatology uses training-fold statistics only; retrained MOANA
  uses the Stage 3 folds.
- Resolution degradation reproduces a flat spectrum exactly.

### S4.9 Steps, checkpoints and verification plots

| step | build | plots (what a correct result looks like) |
|---|---|---|
| 1 | Loading runs, prediction, metric functions | Metric unit tests passing; **PIT histogram** for a synthetic, correctly specified case: flat. ⏸ |
| 2 | Baselines; Lange table transcription | **Retrained MOANA vs published Lange Table 1** (in-sample, same metrics): close, as in the MOANA reproduction. ⏸ |
| 3 | AMT24 CV results | **Metrics table** (all models, both fold schemes); **predicted vs observed** per taxon with error bars; **PIT histograms**, **reliability plots**, **joint-ellipsoid coverage**; **SST permutation importance**. ⏸ |
| 4 | Resolution robustness | **\|Δμ\|/σ_total by degraded grid** per taxon, with the 0.25 criterion line. ⏸ |
| 5 | Transfer | **Metrics table by cruise**; **predicted vs observed**, coloured by cruise. ⏸ |
| 6 | Attribution: known-answer check on MOANA, then Claude Fun | **MOANA Jacobian vs integrated gradients on MOANA** (correlation > 0.9) and occlusion on MOANA; then **Claude Fun maps** per taxon with fold spread and MOANA's Jacobian overlaid; **randomised-model maps**. ⏸ |
| 7 | Validation report (the stage report) | ⏸ |

### S4.10 Done criteria

- All of `test_cf_validation.py` passes.
- Every model in S4.4 evaluated on identical folds and on the transfer set.
- The attribution known-answer check passes before any Claude Fun map is
  interpreted.
- Every plot signed off; validation report written.

# Part C — Later

## C1. SeaFlow + PACE test (when SeaFlow v2 data are available)

Not part of Stages 1–4. Its data step follows Stage 1's conventions and A4.1;
its evaluation follows Stage 4.

SeaFlow v2 Pro/Syn/picoeukaryote abundances from cruises after PACE launch
(2024), matched to PACE OCI L2 Rrs: ±3 h, 5×5 pixel box centred on the ship
position, at least half the box valid after standard L2 flags, box median as
the spectrum and box spread (combined with the L2 Rrs uncertainty product if
available) as σ_Rrs; SST from the SeaFlow underway record. Expected domain
shifts: satellite atmospheric correction vs above-water radiometry, and surface
underway sampling vs ≤10 m CTD bottles. Test only; no training on these pairs in
this phase.

## C2. Open items

None blocking. Settled 2026-10-30: data root (`$OS_COLOR/AMT`); Brewin
compilation contents and transfer matchup (S1.5); σ floor values (S1.3);
detection limits and analysed volumes (Step P5); AMT24 matched-n upper bound
(A1.1). Underway FCM samples: now available; added by S1.10. On the PML follow-up
list, non-blocking: confirmation of AMT28's analysed volume.

## C3. Next phase (next design document)

- Train on AMT and SeaFlow+PACE together, with a data processor that ingests
  the different input forms (in-situ hyperspectral, satellite L2, multispectral)
  into the common (λ, Rrs, σ_Rrs) + SST representation.
- **Input-dependent correlations.** Decide whether `corr_mode="input"`
  becomes the default, based on this phase's joint metrics and the larger
  label set.
- Revisit model size once the number of independent labels is known.
