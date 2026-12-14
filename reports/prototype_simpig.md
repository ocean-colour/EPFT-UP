# Simulated Rrs with a Gaussian pigment feature: the prototype

**Author:** Claude (Opus 5.5), for J. Xavier Prochaska
**Date:** 2026-12-13; revised the same day for `area` = 0.5 (Prototype #6:
the first run's feature, `area` = 0.05, was too weak)
**Status:** prototype complete (Prototype #1–#5 of
`claude_prompts/simulated_spectra.md`). The design decisions behind every choice
are in that file's Q&A → Gaussian (Q1–Q28).
**Reproducibility:** the output file is made by
`scripts/sim_spectra/run_prototype.py` from the recipe
`scripts/sim_spectra/prototype_gaussian.json`. The figures come from
`scripts/sim_spectra/prototype_figures.py`, the numbers from
`scripts/sim_spectra/prototype_stats.py` and
`scripts/sim_spectra/prototype_outliers.py`. All are run with
`conda run -n ocean14`.

---

## 1. Purpose

EPFT-UP needs spectra with a *known* pigment signal, so that algorithms meant to
recover phytoplankton functional types (PFTs) from hyperspectral Rrs can be
tested against the truth. This prototype builds the first such set. It takes
realistic IOP spectra, adds one synthetic absorption feature of known position,
width and strength, and computes Rrs with and without it. The feature is a
Gaussian; real pigments come later.

## 2. Procedure

### 2.1 Source IOPs: PB24

The base spectra are the PB24 HydroLight synthetic dataset of Pitarch & Brando
(Zenodo doi:10.5281/zenodo.11637178, release v5). It has 5000 independent
realisations of water constituents and IOPs on 451 bands, 350–800 nm at 1 nm.
Each realisation carries:

- three labels: `C` (chlorophyll, mg m⁻³), `N` (non-algal particles, g m⁻³) and
  `Y` (a_CDOM(440), m⁻¹);
- the IOP components.

The labels are not generators: at fixed `C`, aph*(440) varies 4.2× across
realisations. From each realisation we form

- total absorption **a = aw + aph + ag + aNAP**,
- water backscattering **bb_w = bbw**, particle backscattering
  **bb_p = bbph + bbNAP**.

These follow the definitions in `retrieve-or-bust`'s PB24 loader. They are read
with `ocpy.hydrolight.pb24.load_iops`, which reads only the IOPs and skips
PB24's 4-D radiance fields. It is bit-identical to the full reader and about 5×
faster. PB24's own HydroLight reflectances are **not** used.

### 2.2 The feature

A pigment is an area-normalised Gaussian added to total absorption:

  Δa(λ) = A / (σ√(2π)) · exp(−(λ − λ0)² / 2σ²),  σ = FWHM / (2√(2 ln 2))

- **A** is the "concentration": the area under the curve, in m⁻¹ nm. The peak
  height is A / (σ√(2π)), which is 0.094 A per nm for a 10 nm FWHM.
- The profile is sampled at the band centres. On the 1 nm grid it sums to A to
  better than 1e-10 for any FWHM ≥ 3 nm. Narrower features are refused.
- A feature near a grid edge is truncated, not renormalised. This does not
  arise at 530 nm.
- Backscattering is not changed. The feature is stored separately (`a_pig`), so
  the truth can always be recovered.

### 2.3 Three random draws per sample

Each simulated sample draws fresh values:

| parameter | draw | prototype setting |
|---|---|---|
| centre λ0 | normal about the nominal value | 530 nm, σ = 2 nm |
| width FWHM | normal about the nominal value, redrawn while below 3 nm | 10 nm, σ = 1 nm |
| area A | uniform, −low% to +high% of the scaled value | −80% to +30% |

**Chlorophyll scaling.** Before the perturbation, the area is scaled with
the realisation's chlorophyll:

  A_scaled = A_ref · (C / C_ref)^p,  with A_ref = 0.5 m⁻¹ nm, C_ref = 1 mg m⁻³, p = 1

so A_ref is the area per unit Chl. Then A = A_scaled · (1 + u/100), with
u ~ U[−80, +30].

**Random numbers.** One generator, seeded from the recipe, picks the
realisations. Each pigment's three draws come from their own child generators
of it. As a result, changing one draw, or the realisation filter, leaves the
others unchanged, and a recipe always reproduces its file.

### 2.4 Radiative transfer: O25 at nadir

Rrs is computed with `retrieve-or-bust`'s "O25 (PB24_nadir)" model
(`robust.rt.o25.Rrs_o25_nadir`). It is the four-coefficient form of Pitarch et
al. (2025):

  Rrs = (Gw0 + Gw1 ω_w) ω_w + (Gp0 + Gp1 ω_p) ω_p,  ω_w = bb_w/(a+bb),  ω_p = bb_p/(a+bb)

Its coefficients were fitted on PB24 at nadir view for solar zeniths of 0–70°.
Held out on PB24, it reproduces HydroLight Rrs to 1.165% median and 3.78% q90.
We use it at nadir view with the sun overhead (θs = 0) and evaluate it in
float64.

Every sample carries a matched pair from the same model:

- **Rrs_base** = O25(a, bb_w, bb_p)
- **Rrs** = O25(a + Σ a_pig, bb_w, bb_p)

The pigment signal ΔRrs = Rrs − Rrs_base is therefore free of model error, and
it is not mixed with the ~1% difference between O25 and HydroLight.

### 2.5 What is left out

- **Inelastic processes:** no Raman scattering, no chlorophyll or CDOM
  fluorescence. O25 is elastic, and PB24 is Raman-free. The injected pigment
  does not fluoresce.
- **Noise:** the spectra are noise-free. Sensor noise (e.g. PACE OCI, via
  `epft_up/sdp/noise.py`) is planned for a later stage.
- **Geometry:** nadir view and a single solar zenith only.
- **Sensor bands:** spectra are on PB24's native 1 nm grid, not PACE OCI's band
  set.
- **Pigment physics:** one Gaussian per pigment. There are no real pigment
  spectra, no package effect, and no co-variation between pigments beyond the
  shared Chl scaling.

## 3. The prototype run

### 3.1 Recipe

`scripts/sim_spectra/prototype_gaussian.json`:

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

Your Q28 answer set the centre (530 nm), the width (10 nm) and the area range
(−80% to +30%). You raised `area` from my first placeholder, 0.05, to
**0.5 m⁻¹ nm per mg m⁻³** (a peak of ≈0.047 m⁻¹ per mg m⁻³), because the
first feature was too weak. Two values remain **Claude's placeholders**:

- `sigma_wave0` = 2 nm;
- `sigma_fwhm` = 1 nm.

The seed and the run size (200 × 5) are also mine. Only `area` changed between
the two runs, and each draw has its own random generator, so the realisations,
the samples, the realised λ0, FWHM and area/area_scaled, and the example
panels are identical in both. The second file differs from the first only in
that every `a_pig` is ten times larger.

### 3.2 Output file

`$OS_COLOR/EPFT-UP/sim_spectra/sim_gaussian_prototype.nc` (14.5 MB, netCDF4;
regenerated 2026-12-14 01:34 UTC; a run takes about 4 s):

| dims | |
|---|---|
| `sample` | 1000 (200 realisations × 5, realisation-major, ids ascending) |
| `pigment` | 1 (`gauss530`) |
| `wave` | 451 (350–800 nm) |

| variable | dims | units | meaning |
|---|---|---|---|
| `realisation` | sample | – | PB24 id |
| `C` | sample | mg m⁻³ | PB24 chlorophyll |
| `a` | sample, wave | m⁻¹ | total absorption *without* the features |
| `a_pig` | sample, pigment, wave | m⁻¹ | each feature |
| `Rrs_base` | sample, wave | sr⁻¹ | O25, without the features |
| `Rrs` | sample, wave | sr⁻¹ | O25, with them |
| `wave0`, `fwhm` | sample, pigment | nm | realised centre and width |
| `area` | sample, pigment | m⁻¹ nm | realised area |
| `area_scaled` | sample, pigment | m⁻¹ nm | area before the perturbation |

The global attributes carry the provenance:

- the recipe, both verbatim and with defaults filled in;
- θs;
- the RT model name and its provenance string;
- the `robust` version and commit (`205a5e4`);
- the `epft_up` version and commit (`5effb32-dirty`; the sim_spectra code was
  not yet committed);
- the `ocpy` PB24 reader version and commit (`13b22d6`);
- the PB24 source;
- the creation time;
- the statements "elastic only" and "no noise".

**Checks on this file.** Every Rrs is finite and positive (minimum
5.4 × 10⁻⁶ sr⁻¹, the same as the first run, since it is set by the darkest base
spectrum). ΔRrs is negative at the band nearest every realised centre and never
positive anywhere. Σ_λ a_pig equals `area` to 4 × 10⁻¹⁶. None of the prompt's
stop conditions was met.

## 4. Results

### 4.1 Examples

The six examples below are the samples whose C lies nearest the 0, 20, 40, 60,
80 and 100th percentiles of C over the 200 realisations. They run from
0.003 to 661 mg m⁻³.

![Rrs with and without the pigment](figures/sim_spectra/fig_rrs_examples.png)

*Figure 1. Rrs without (blue) and with (orange) the 530 nm feature, for six
samples spread over C. The panel beneath each shows ΔRrs = Rrs − Rrs_base; the
dotted line marks the realised centre. Note the scale factor on each ΔRrs axis:
the peak |ΔRrs| runs from 5.6 × 10⁻⁶ sr⁻¹ (C = 0.003) to 4.3 × 10⁻³ sr⁻¹
(C = 1.04). The peak relative change runs from 0.4% to 60%
(`scripts/sim_spectra/prototype_examples.py`).*

![Rrs, zoomed to 480–580 nm](figures/sim_spectra/fig_rrs_examples_zoom.png)

*Figure 2. As Figure 1, zoomed to 480–580 nm. A dip is visible by eye in the
upper panels from C ≈ 0.07 mg m⁻³ upwards (a 7% peak change). It is not
visible in the two clearest samples (0.4–0.6%). From C ≈ 1 mg m⁻³ it is a
deep, well-defined trough.*

![Absorption with and without the pigment](figures/sim_spectra/fig_absorption_examples.png)

*Figure 3. Absorption for the same samples, on a log scale: a (blue) and
a + Σ a_pig (orange). In the C = 661 mg m⁻³ sample the feature's peak exceeds
the water's own absorption at 530 nm (a_pig/a = 1.4).*

![Histograms of the realised draws](figures/sim_spectra/fig_draw_histograms.png)

*Figure 4. Realised λ0, FWHM and area/area_scaled over all 1000 samples. They
match the recipe: λ0 has a median of 530 nm and a range of 524–536 nm; FWHM has
a median of 10.0 nm and a range of 7.3–13.3 nm, so none came near the 3 nm
floor; the area ratio is flat on 0.20–1.30.*

### 4.2 How strong is the feature?

Peak relative signal, max over λ of |ΔRrs| / Rrs_base, by C tercile (tercile
edges 0.054 and 0.39 mg m⁻³):

| | n | q0 | q5 | q25 | q50 | q75 | q95 | q100 |
|---|---|---|---|---|---|---|---|---|
| all | 1000 | 0.00087 | 0.0043 | 0.020 | **0.072** | 0.21 | 0.60 | 0.84 |
| C low | 330 | 0.00087 | 0.0025 | 0.0061 | 0.013 | 0.023 | 0.042 | 0.056 |
| C mid | 335 | 0.010 | 0.020 | 0.045 | 0.077 | 0.13 | 0.20 | 0.28 |
| C high | 335 | 0.017 | 0.080 | 0.18 | 0.30 | 0.49 | 0.72 | 0.84 |

Peak absolute signal, max over λ of |ΔRrs| (sr⁻¹):

| | n | q0 | q5 | q25 | q50 | q75 | q95 | q100 |
|---|---|---|---|---|---|---|---|---|
| all | 1000 | 1.2e-06 | 6.4e-06 | 3.8e-05 | **2.3e-04** | 1.9e-03 | 1.1e-02 | 3.3e-02 |
| C low | 330 | 1.2e-06 | 3.4e-06 | 9.9e-06 | 2.1e-05 | 4.2e-05 | 1.3e-04 | 2.6e-04 |
| C mid | 335 | 1.4e-05 | 4.2e-05 | 1.1e-04 | 2.2e-04 | 4.3e-04 | 2.2e-03 | 6.6e-03 |
| C high | 335 | 1.2e-04 | 4.5e-04 | 1.5e-03 | 3.0e-03 | 7.5e-03 | 1.5e-02 | 3.3e-02 |

Peak Σ a_pig / a in 510–550 nm:

| | n | q0 | q5 | q25 | q50 | q75 | q95 | q100 |
|---|---|---|---|---|---|---|---|---|
| all | 1000 | 0.00088 | 0.0044 | 0.021 | **0.080** | 0.26 | 1.35 | 4.34 |
| C low | 330 | 0.00088 | 0.0025 | 0.0062 | 0.013 | 0.023 | 0.044 | 0.058 |
| C mid | 335 | 0.011 | 0.022 | 0.048 | 0.083 | 0.15 | 0.25 | 0.39 |
| C high | 335 | 0.035 | 0.10 | 0.23 | 0.42 | 0.91 | 2.26 | 4.34 |

The peak relative ΔRrs falls at the realised centre: the median wavelength is
530 nm, matching the λ0 distribution exactly. Of all samples:

- 99.9% have a peak relative signal above 0.1%, 86% above 1%, 57% above 5%
  and 42% above 10%;
- in absolute terms, 91% exceed 10⁻⁵ sr⁻¹, 61% exceed 10⁻⁴ sr⁻¹ and 32% exceed
  10⁻³ sr⁻¹;
- in absorption, the feature's peak is more than 10% of a at 510–550 nm in 45%
  of samples, more than 50% in 15%, and **larger than a itself in 7%**.

![Feature strength against chlorophyll](figures/sim_spectra/fig_feature_strength.png)

*Figure 5. Peak relative ΔRrs (left) and peak a_pig/a near 530 nm (right)
against C, one point per sample. Each realisation contributes five points,
spread by the area draw.*

**What the numbers say:**

1. **The relative Rrs signal is, to first order, the fractional absorption
   added, while the feature is weak.** For small Δa the O25 form gives
   ΔRrs/Rrs ≈ −Δa/(a + bb).
   - In the lowest C tercile the two tables agree to within ~3% (median
     0.013 against 0.013).
   - At the overall median they already differ by 10% (0.072 against 0.080).
   - In the highest tercile the relative signal falls well short (median 0.30
     against 0.42), and it cannot pass 100% however large a_pig/a becomes
     (0.84 against 4.34 at the maximum).

   So a_pig/a is a cheap, model-free proxy for weak features only. Going from
   `area` 0.05 to 0.5 multiplied a_pig/a by exactly 10 but the median relative
   signal by 9.4 (0.0076 → 0.072), the 95th percentile by 4.8 and the
   maximum by 2.5.
2. **The feature grows roughly linearly with C up to C ≈ 1 mg m⁻³, then
   saturates.** Above that, the added absorption is a large fraction of the
   total, and Rrs responds less than proportionally (point 1). The relative
   signal levels off at ~50–85% (Figure 5, left), while a_pig/a keeps rising
   to above 1 (Figure 5, right).
3. **PB24 is weighted toward clear water.** Median C is 0.14 mg m⁻³ and the
   lowest tercile is below 0.054. With A ∝ C, that third of the samples has
   a median relative signal of 1.3% (maximum 5.6%) and a median absolute one of
   2.1 × 10⁻⁵ sr⁻¹ (maximum 2.6 × 10⁻⁴). Whether that is detectable depends on
   sensor noise, which this stage does not add (§5, item 4).
4. **A high C does not guarantee a strong signal.** The outlier group near
   C = 139 mg m⁻³ in Figure 5 (median peak relative ΔRrs 8%, against medians
   of 28–79% for the other six realisations with C > 20) is realisation
   #775. It has N = 1710 g m⁻³ of non-algal particles, with aNAP = 29 m⁻¹ and
   bb = 25 m⁻¹ at 530 nm, which swamps the feature (`prototype_outliers.py`).
   Scaling A with C alone ignores what else absorbs and backscatters.

## 5. Open choices

1. **The area is now strong, perhaps unrealistically so.** At 0.5 m⁻¹ nm per
   mg m⁻³ and 10 nm FWHM the feature's peak is 0.047 m⁻¹ per mg m⁻³. That is
   1–5 times the commonly quoted range of chlorophyll-specific aph at 440 nm
   (≈0.01–0.04 m² mg⁻¹), i.e. one narrow feature absorbing more per unit Chl
   than all phytoplankton pigments together at their blue peak. In 7% of
   samples it exceeds the water's total absorption at 530 nm. That is useful
   for testing whether an algorithm can see a feature at all, but a
   literature-based value for a real target pigment should replace it before
   any claim about detectability. The centre and width spreads (2 nm, 1 nm)
   remain my placeholders.
2. **`chl_range` is off.** Realisations up to C = 661 mg m⁻³, and extreme
   sediment waters such as #775, are included. Restricting C to an open-ocean
   range (say 0.01–10 mg m⁻³), or filtering on N, would keep the set closer to
   where PACE PFT retrievals will be used.
3. **Scaling variable.** As Q11 anticipated, scaling with the label C gives a
   broad spread of a_pig/a at fixed C (Figure 5). Scaling with aph(676) from
   the spectrum itself, or with a_pig/a directly, would give tighter control
   over the signal strength if that is what the test needs.
4. **Next stage.** Add sensor noise (PACE OCI per-band σ, `epft_up/sdp/noise.py`)
   and resample to OCI bands, so that "detectable" can be quantified rather than
   inferred.
