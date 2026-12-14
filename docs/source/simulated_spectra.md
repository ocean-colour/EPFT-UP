# Simulated spectra with Gaussian pigment features

This page explains how to make a set of simulated remote-sensing reflectance
(Rrs) spectra in which one or more pigment absorption features have been
added. It covers what the code does, the JSON recipe that controls a run, the
commands to run, and the netCDF file that comes out.

The code lives in [`epft_up/sim_spectra/`](https://github.com/ocean-colour/EPFT-UP/tree/main/epft_up/sim_spectra). Its first
use, a single feature at 530 nm, is written up in
[`reports/prototype_simpig.md`](https://github.com/ocean-colour/EPFT-UP/blob/main/reports/prototype_simpig.md).

## Contents

1. [What a run does](#1-what-a-run-does)
2. [Requirements](#2-requirements)
3. [Quick start](#3-quick-start)
4. [The recipe (JSON)](#4-the-recipe-json)
5. [Running a recipe](#5-running-a-recipe)
6. [The output file](#6-the-output-file)
7. [Figures and statistics](#7-figures-and-statistics)
8. [Reproducibility](#8-reproducibility)
9. [Limitations](#9-limitations)
10. [Where the code is](#10-where-the-code-is)

## 1. What a run does

A run starts from the PB24 dataset (Pitarch & Brando, HydroLight simulations,
[Zenodo doi:10.5281/zenodo.11637178](https://doi.org/10.5281/zenodo.11637178),
release v5). It has 5000 realisations, each with inherent optical properties
(IOPs) on a 1 nm grid from 350 to 800 nm and a chlorophyll label `C`
(mg m⁻³).

For each chosen realisation the run:

1. Reads the IOPs and forms the total absorption and the two backscattering
   terms:

   ```
   a    = aw + aph + ag + aNAP        (m⁻¹)
   bb_w = bbw                         (m⁻¹)
   bb_p = bbph + bbNAP                (m⁻¹)
   ```

2. Makes `n_per_realisation` samples. For each sample and each pigment it
   draws a centre λ0, a width (FWHM) and an area A, then builds the feature
   as an area-normalised Gaussian:

   ```
   a_pig(λ) = A / (σ √(2π)) · exp(−(λ − λ0)² / 2σ²),    σ = FWHM / (2 √(2 ln 2))
   ```

   The area A (m⁻¹ nm) plays the role of a pigment concentration. The peak
   height is `A / (σ √(2π)) ≈ 0.939 · A / FWHM` (m⁻¹).

3. Computes Rrs twice with the same backscattering:

   ```
   Rrs_base = O25(a)                    no pigment feature
   Rrs      = O25(a + Σ_pigments a_pig) with the pigment feature(s)
   ```

`O25` is the Pitarch et al. (2025) nadir Rrs model as implemented in the
`robust` package (`robust.rt.o25.Rrs_o25_nadir`, from `retrieve-or-bust`). On
PB24 it matches HydroLight to 1.2% median. Rrs is above-water, nadir view,
elastic scattering only, and noise-free.

The pigment signal is then `Rrs − Rrs_base`. Only absorption changes; the
backscattering is left as it is.

## 2. Requirements

**Python environment.** `ocean14` (`conda run -n ocean14 ...`). All commands
below are run from the repository root. `epft_up` is not installed as a
package; the scripts put the repository root on `sys.path` themselves.

**Packages** (see [`requirements.txt`](https://github.com/ocean-colour/EPFT-UP/blob/main/requirements.txt)):

| Package | Needed for | Notes |
|---|---|---|
| `ocpy` | reading PB24 (`ocpy.hydrolight.pb24.load_iops`) | `load_iops` is on ocpy's **`pb24`** branch until that is merged into main |
| `robust` (`retrieve-or-bust`) | the O25 Rrs model | currently the **`fit-pb24`** branch |
| `jax` | used by `robust` | switched to 64-bit on import (see §9) |
| `numpy`, `xarray`, `netCDF4`, `matplotlib` | the rest | |

**Data.** The PB24 hyperspectral files `SD_hyp_no_R_NNNN.nc` must be in
`$OS_COLOR/SD/v5/`.

**Environment variable.** `OS_COLOR` must be set. Output goes to
`$OS_COLOR/EPFT-UP/sim_spectra/` by default. Output files are large and are
never kept in git.

## 3. Quick start

The prototype recipe is
[`scripts/sim_spectra/prototype_gaussian.json`](https://github.com/ocean-colour/EPFT-UP/blob/main/scripts/sim_spectra/prototype_gaussian.json).
It specifies 200 random realisations × 5 samples, with one feature at 530 nm.
To run it:

```bash
conda run -n ocean14 python scripts/sim_spectra/run_prototype.py
```

This writes `$OS_COLOR/EPFT-UP/sim_spectra/sim_gaussian_prototype.nc`
(about 15 MB, a few seconds), prints the dataset, and runs the checks of
§5.1. If the file already exists the run stops; add `--clobber` to
overwrite it.

Any other recipe runs the same way with `run_recipe.py` (§5.1):

```bash
conda run -n ocean14 python scripts/sim_spectra/run_recipe.py my_recipe.json
```

## 4. The recipe (JSON)

A recipe has two blocks: `run` (which realisations, how many samples, where
the output goes) and `pigments` (a list of features). Here is the prototype
recipe:

```json
{
  "run": {
    "n_realisations": 200,
    "selection": "random",
    "n_per_realisation": 5,
    "seed": 20261213,
    "theta_s": 0.0,
    "chl_range": null,
    "outfile": "sim_gaussian_prototype.nc"
  },
  "pigments": [
    {
      "name": "gauss530",
      "wave0": 530.0,
      "fwhm": 10.0,
      "area": 0.5,
      "sigma_wave0": 2.0,
      "sigma_fwhm": 1.0,
      "area_pert_low_pct": 80.0,
      "area_pert_high_pct": 30.0,
      "scale_with_chl": true,
      "chl_ref": 1.0,
      "chl_exponent": 1.0
    }
  ]
}
```

The recipe is checked strictly before any work is done:

- An unknown key, a missing required key, a value of the wrong type or out of
  range, an empty `pigments` list, or two pigments with the same name each
  stop the run with a `ValueError` that names the offending key.
- Optional keys that are left out take the defaults below.
- JSON `true`/`false` are not accepted as numbers.

### 4.1 The `run` block

| Key | Required? | Default | Meaning |
|---|---|---|---|
| `n_realisations` | yes | | Number of PB24 realisations to use (integer ≥ 1). |
| `selection` | yes | | `"sequential"`: the first `n_realisations` eligible ids in ascending order. `"random"`: that many eligible ids drawn without replacement (stored in ascending order). |
| `seed` | yes | | Integer ≥ 0. Seeds the one random-number generator of the run (§8). |
| `outfile` | yes | | A bare file name ending in `.nc` (no directory). |
| `n_per_realisation` | no | `1` | Samples per realisation (integer ≥ 1). Each gets its own draws of the feature parameters; the PB24 IOPs are the same. |
| `theta_s` | no | `0.0` | Solar zenith angle above water, degrees, in [0, 90]. One value for the whole run. O25 was fitted for θs ≤ 70°; beyond that `robust` warns and extrapolates. |
| `chl_range` | no | `null` | `[C_min, C_max]` (mg m⁻³, 0 ≤ C_min < C_max): use only realisations whose `C` is in this range, inclusive. Setting it adds about 30 s, because the `C` of all 5000 realisations must be read first. |

### 4.2 Each entry of `pigments`

| Key | Required? | Default | Units | Meaning |
|---|---|---|---|---|
| `name` | yes | | | Label of the feature (non-empty, unique). It becomes the `pigment` coordinate in the output. |
| `wave0` | yes | | nm | Nominal centre (> 0). |
| `fwhm` | yes | | nm | Nominal full width at half maximum (≥ 3). |
| `area` | yes | | m⁻¹ nm | Nominal area (≥ 0). With `scale_with_chl`, this is the area at `C = chl_ref`. |
| `sigma_wave0` | no | `0.0` | nm | Standard deviation of the centre (≥ 0). 0 turns the draw off. |
| `sigma_fwhm` | no | `0.0` | nm | Standard deviation of the FWHM (≥ 0). 0 turns the draw off. |
| `area_pert_low_pct` | no | `0.0` | % | Largest downward change of the area, in [0, 100]. |
| `area_pert_high_pct` | no | `0.0` | % | Largest upward change of the area (≥ 0). |
| `scale_with_chl` | no | `false` | | If `true`, the area scales with the realisation's chlorophyll (below). |
| `chl_ref` | no | `1.0` | mg m⁻³ | Reference chlorophyll for the scaling (> 0). |
| `chl_exponent` | no | `1.0` | | Power-law exponent `p` of the scaling. |

### 4.3 How each sample's parameters are drawn

For each sample and each pigment:

- **Centre.** `λ0 ~ Normal(wave0, sigma_wave0)`.
- **Width.** `FWHM ~ Normal(fwhm, sigma_fwhm)`. Any draw below 3 nm is
  redrawn, so the result is a normal distribution truncated at 3 nm. The
  floor keeps the point-sampled feature's sum on the 1 nm grid equal to its
  area.
- **Area.** First scaled, then perturbed:

  ```
  A_scaled = area · (C / chl_ref)^chl_exponent    if scale_with_chl, else area
  A        = A_scaled · (1 + u/100),              u ~ Uniform[−area_pert_low_pct, +area_pert_high_pct]
  ```

  So with `low = 80` and `high = 30`, A lies anywhere between 0.2 and
  1.3 × `A_scaled`, with every value in that range equally likely.

A spread of 0, or both percentages 0, means the nominal value is used exactly
for every sample.

Features with more than one pigment are drawn independently and summed into
`a` before Rrs is computed.

**Features near the grid edge.** `A` is the area of the whole Gaussian. A
feature that runs off the 350–800 nm grid is cut off, not rescaled, so the
part that remains on the grid has less than `A`.

### 4.4 Choosing an area

The area is easier to choose from the peak height you want:

```
area ≈ peak height (m⁻¹) × FWHM (nm) / 0.939
```

For example, the prototype's `area = 0.5` with FWHM = 10 nm gives a peak of
0.047 m⁻¹ at C = 1 mg m⁻³. That is 1–5 times the usual chlorophyll-specific
phytoplankton absorption at 440 nm, which makes it a strong test feature
rather than a realistic pigment. The report
([§4.2](https://github.com/ocean-colour/EPFT-UP/blob/main/reports/prototype_simpig.md)) shows how the Rrs signal responds
to the area. Two points from it matter here:

- for weak features, the relative change in Rrs is close to `a_pig / (a + bb)`;
- for strong ones the change levels off, so doubling the area does not double
  the signal.

With `scale_with_chl` and `chl_exponent = 1`, the feature grows in
proportion to `C`. In the prototype `C` spans 0.003 to 660 mg m⁻³, so the
feature's area spans five orders of magnitude too. Use `chl_range` to restrict it.

### 4.5 Example: two features, a fixed chlorophyll range

```json
{
  "run": {
    "n_realisations": 500,
    "selection": "random",
    "n_per_realisation": 2,
    "seed": 42,
    "chl_range": [0.1, 10.0],
    "outfile": "sim_two_pigments.nc"
  },
  "pigments": [
    {"name": "p470", "wave0": 470.0, "fwhm": 20.0, "area": 0.2,
     "sigma_wave0": 3.0, "sigma_fwhm": 2.0,
     "area_pert_low_pct": 50.0, "area_pert_high_pct": 50.0,
     "scale_with_chl": true},
    {"name": "p530", "wave0": 530.0, "fwhm": 10.0, "area": 0.1,
     "scale_with_chl": true, "chl_exponent": 0.8}
  ]
}
```

## 5. Running a recipe

### 5.1 Any recipe

From the repository root:

```bash
conda run -n ocean14 python scripts/sim_spectra/run_recipe.py RECIPE.json \
    [--clobber] [--outdir DIR] [--quiet]
```

| Option | Meaning |
|---|---|
| `RECIPE.json` | the recipe (§4); it can be anywhere |
| `--clobber` | overwrite an existing output file (otherwise the run stops before doing any work) |
| `--outdir DIR` | write to `DIR/<outfile>` instead of `$OS_COLOR/EPFT-UP/sim_spectra/<outfile>` |
| `--quiet` | do not print the dataset |

After writing the file, the script runs `simulate.check_output`. It
reports a problem (a line starting `STOP:`) if any `Rrs` or `Rrs_base` is
non-finite or negative, or if adding a feature raises Rrs at the band
nearest its centre. Otherwise it prints `checks passed`.

| Exit status | Meaning |
|---|---|
| 0 | file written, checks passed |
| 1 | file written, a check failed (the file is kept for inspection) |
| 2 | nothing written: invalid recipe, or the output exists without `--clobber` |

The same run from Python is
`simulate.run_simulation(recipe_path, clobber=False, outdir=None)`:

- `recipe_path`: the JSON recipe.
- `clobber`: if `False` (the default), the run stops with `FileExistsError`
  when the output file already exists. This check happens before any work.
- `outdir`: the output directory. The default is
  `$OS_COLOR/EPFT-UP/sim_spectra/`; it is created if needed.
- Returns the path of the file written.

`simulate.check_output(ds)` returns the list of problems (empty if none)
for any dataset with this layout.

The run's steps are, in order:

1. read and check the recipe;
2. seed the generator;
3. list the PB24 realisations (reading their `C` if `chl_range` is set);
4. select;
5. read the IOPs;
6. draw the features and compute both Rrs;
7. write the netCDF.

A run of 200 realisations takes a few seconds; reading the IOPs costs about
6 ms per realisation.

### 5.2 Without writing a file

`simulate_core(wave, a, bb_w, bb_p, chl, realisation, recipe, rng)` does the
drawing and the radiative transfer on arrays you supply and returns the
`xarray.Dataset` without touching the disk. Use it with IOPs from another
source, or in tests. `recipe` must be a validated recipe: use
`simulate.validate_recipe(dict)` or `simulate.read_recipe(path)[0]`.

### 5.3 The prototype

`scripts/sim_spectra/run_prototype.py [--clobber]` is `run_recipe.py` with
the recipe fixed to `scripts/sim_spectra/prototype_gaussian.json` (§3).

## 6. The output file

One netCDF4 file per run, at `<outdir>/<outfile>`. Samples are ordered by
realisation: sample `s` comes from realisation `s // n_per_realisation`, in
ascending id order.

### 6.1 Dimensions and coordinates

| Name | Size | Meaning |
|---|---|---|
| `sample` | `n_realisations × n_per_realisation` | sample index, 0, 1, … |
| `pigment` | number of pigments | pigment `name`s, in recipe order |
| `wave` | 451 | wavelength, 350–800 nm, 1 nm (nm) |

### 6.2 Variables

| Variable | Dimensions | Units | Meaning |
|---|---|---|---|
| `realisation` | sample | | PB24 realisation id (1–5000) |
| `C` | sample | mg m⁻³ | PB24 chlorophyll of that realisation |
| `a` | sample, wave | m⁻¹ | total absorption **without** the features (aw + aph + ag + aNAP) |
| `a_pig` | sample, pigment, wave | m⁻¹ | absorption of each feature |
| `Rrs_base` | sample, wave | sr⁻¹ | Rrs without the features, `O25(a)` |
| `Rrs` | sample, wave | sr⁻¹ | Rrs with the features, `O25(a + Σ a_pig)` |
| `wave0` | sample, pigment | nm | drawn centre |
| `fwhm` | sample, pigment | nm | drawn FWHM |
| `area` | sample, pigment | m⁻¹ nm | area after the perturbation (the one used) |
| `area_scaled` | sample, pigment | m⁻¹ nm | area before the perturbation (after chlorophyll scaling, if any) |

The file does not store the backscattering (`bb_w`, `bb_p`). To get it, read
PB24 again by `realisation` with `ocpy.hydrolight.pb24.load_iops`.

### 6.3 Global attributes (provenance)

| Attribute | Content |
|---|---|
| `title` | fixed description |
| `recipe` | the recipe file, verbatim |
| `recipe_resolved` | the recipe as JSON with every default filled in |
| `theta_s`, `theta_s_units`, `view` | geometry (`view` is always `nadir`) |
| `rt_model`, `rt_provenance`, `rt_package`, `rt_package_commit`, `rt_scope` | the Rrs model and the `retrieve-or-bust` commit |
| `epft_up_version`, `epft_up_commit` | this repository; the commit ends in `-dirty` if there were uncommitted changes |
| `ocpy_pb24_reader_version`, `ocpy_commit` | the PB24 reader |
| `pb24_source` | the dataset and release |
| `created` | UTC time of writing |
| `physics`, `noise` | `elastic only`; `none` |

For a clean provenance record, commit before a production run, so that the
commits are not `-dirty`.

### 6.4 Reading it

```python
import os
import xarray

path = os.path.join(os.environ["OS_COLOR"], "EPFT-UP", "sim_spectra",
                    "sim_gaussian_prototype.nc")
ds = xarray.load_dataset(path)

dRrs = ds["Rrs"] - ds["Rrs_base"]          # pigment signal (sr⁻¹), ≤ 0
rel = dRrs / ds["Rrs_base"]                # relative signal
a_tot = ds["a"] + ds["a_pig"].sum("pigment")
```

## 7. Figures and statistics

[`epft_up/sim_spectra/plots.py`](https://github.com/ocean-colour/EPFT-UP/blob/main/epft_up/sim_spectra/plots.py) has
plotting functions that take the output dataset:

| Function | Figure |
|---|---|
| `plot_rrs_examples(ds, samples, wave_range=None)` | Rrs with and without the features for chosen samples; `wave_range` zooms in |
| `plot_absorption_examples(ds, samples, log=True)` | `a` and `a + Σ a_pig` for chosen samples |
| `plot_draw_histograms(ds, pigment=None, bins=30)` | histograms of one pigment's drawn `wave0`, `fwhm` and `area / area_scaled` |
| `feature_strength(ds, window=(510, 550))` | per sample: peak relative and absolute ΔRrs over all wavelengths, and peak `Σ a_pig / a` in the window (no plot) |
| `plot_feature_strength(ds, window=(510, 550))` | those strengths against `C` |

The prototype scripts in
[`scripts/sim_spectra/`](https://github.com/ocean-colour/EPFT-UP/tree/main/scripts/sim_spectra) make the figures and
numbers of the report. All of them read
`$OS_COLOR/EPFT-UP/sim_spectra/sim_gaussian_prototype.nc`; the path is fixed
in `prototype_figures.py`.

```bash
conda run -n ocean14 python scripts/sim_spectra/prototype_figures.py   # 5 PNGs in reports/figures/sim_spectra/
conda run -n ocean14 python scripts/sim_spectra/prototype_stats.py     # tables + prototype_stats.json
conda run -n ocean14 python scripts/sim_spectra/prototype_examples.py  # strength of the 6 example samples
conda run -n ocean14 python scripts/sim_spectra/prototype_outliers.py  # IOP budget of the C > 20 realisations
```

`prototype_figures.py` chooses its six examples by rule, not by eye. For
each `C` quantile 0, 0.2, …, 1, it takes the sample whose `C` is nearest,
using only the first sample of each realisation.

## 8. Reproducibility

The same recipe reproduces the same file exactly, apart from the `created`
and commit attributes. The run uses one generator,
`numpy.random.default_rng(seed)`:

1. Random selection draws from it directly.
2. It then spawns three child generators per pigment, in recipe order: one
   for the centre, one for the width, one for the area perturbation.

Because each draw has its own generator, changing one setting (switching a
spread on or off, changing `sigma_fwhm`) leaves the other draws' values
unchanged. A draw that is off uses no random numbers. Changing the
selection (`n_realisations`, `chl_range`, `selection`) changes which
realisation each draw is paired with, and inserting a pigment ahead of an
existing one gives that pigment new draws (appending one at the end does
not). `scripts/sim_spectra/check_spawn_order.py` checks these statements.

## 9. Limitations

- **Physics.** Elastic scattering only: there is no Raman scattering and no
  chlorophyll fluorescence. The view is nadir only, and the run uses one
  solar zenith.
- **Accuracy.** O25 reproduces PB24 HydroLight Rrs to about 1.2% (median)
  and 3.8% (90th percentile). The pigment signal is a difference of two O25
  spectra, so this error largely cancels in it.
- **Noise.** None is added; the spectra are noise-free and on PB24's 1 nm
  grid.
- **Absorption only.** The feature changes absorption only; it does not
  change backscattering.
- **64-bit JAX.** Importing `epft_up.sim_spectra.rt` (and therefore
  `simulate`) turns on JAX 64-bit mode for the whole Python process, because
  the pigment signal is a small difference of two reflectances. If something
  turns it off again, `Rrs_from_iops` refuses to run.

## 10. Where the code is

The API reference documents every function:
{doc}`simulate <api/sim_spectra/simulate>`,
{doc}`gaussian <api/sim_spectra/gaussian>`,
{doc}`rt <api/sim_spectra/rt>` and
{doc}`plots <api/sim_spectra/plots>`. These links work on the
documentation site only; on GitHub, follow the file links below.

| File | Contents |
|---|---|
| [`epft_up/sim_spectra/gaussian.py`](https://github.com/ocean-colour/EPFT-UP/blob/main/epft_up/sim_spectra/gaussian.py) | the Gaussian profile and the draws (§4.3) |
| [`epft_up/sim_spectra/rt.py`](https://github.com/ocean-colour/EPFT-UP/blob/main/epft_up/sim_spectra/rt.py) | the O25 wrapper `Rrs_from_iops` and its provenance |
| [`epft_up/sim_spectra/simulate.py`](https://github.com/ocean-colour/EPFT-UP/blob/main/epft_up/sim_spectra/simulate.py) | recipe checks, selection, PB24 reading, `simulate_core`, `run_simulation`, `check_output` |
| [`epft_up/sim_spectra/plots.py`](https://github.com/ocean-colour/EPFT-UP/blob/main/epft_up/sim_spectra/plots.py) | figures (§7) |
| `epft_up/tests/test_sim_spectra_*.py` | unit tests. They skip cleanly when `robust` or the PB24 files are missing. |
| [`scripts/sim_spectra/`](https://github.com/ocean-colour/EPFT-UP/tree/main/scripts/sim_spectra) | `run_recipe.py` (the command line, §5.1), and the prototype recipe and scripts (§3, §7) |
