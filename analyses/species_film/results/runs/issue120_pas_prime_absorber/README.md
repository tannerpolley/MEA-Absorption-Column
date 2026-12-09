# Issue 120 · Standalone PAS′ absorber and reboiler screen

The study explicitly selects Fit A (P0) as its absorber control. Fit A remains the published four-amine donor set. PAS′ is the qualified standalone MEA stripper and process candidate from closed [Amine-Thermodynamics #450](https://github.com/tannerpolley/Amine-Thermodynamics/issues/450), commit `07f9480d6`. This study compares the two sets on the existing absorber and thermodynamic screening bases.

The [dataset checksums and provenance](../../../../../src/mea_absorption_column/data/epcsaft_datasets/MEA_PAS_prime_standalone/provenance.json) records all three bundle hashes, the upstream handoff hash and the locked Engine and wheel. The upstream P0 and retained Fit A parameter files are distinct exports. They share all calorics and the same reaction equations and limits. Fifteen scalar parameter records differ slightly and two interaction laws use different reference temperatures. At 30 wt% MEA the 24 absolute-pressure liquid probes from 313.15 to 393.15 K show at most 0.000058 Pa CO₂ fugacity difference. The linked provenance file gives the phase-state comparisons and parameter differences. Retained Fit A supplies the NCCC absorber controls. The duty and calorimetry comparisons use the exact upstream P0 endpoint. The 135 matched duty rows differ from the retained Fit A export by at most 5.54 × 10⁻¹⁰ GJ/t CO₂, with identical pressure dispositions. [P0 duty readback](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper/p0_fit_a_duty_parity.json)

## Dugas wetted-wall calibration

The #111/#114 common basis uses 48 wet inlet conditions at 40 and 60 °C, grouped into six training groups at loadings 0.252, 0.351 and 0.432 mol CO₂/mol MEA and two full holdouts at 0.496. Both arms were run on the locked Engine wheel with the 24-cell stationary film, wet-gas balance, product liquid-transfer coefficient for film thickness, loaded MD ionic diffusivities and the same 16 sampled multipliers per group. The fit minimizes mean squared relative slope error with equal training-group weights on the original ⅓–3 interval. Predictions at the fitted multiplier include the measured inlet and outlet settings and the model thermodynamic zero.

| Slope calibration | P0 (Fit A) | PAS′ |
| --- | ---: | ---: |
| Global multiplier | 0.5902 | 0.6500 |
| Leave-one-training-group-out range | 0.5137–0.6964 | 0.5693–0.7618 |
| 40 °C, 0.496 holdout slope error | +12.9% | +0.2% |
| 40 °C, 0.496 holdout flux RMSE (mmol m⁻² s⁻¹) | 0.804 | 0.533 |
| 60 °C, 0.496 holdout slope error | −45.0% | −49.4% |
| 60 °C, 0.496 holdout flux RMSE (mmol m⁻² s⁻¹) | 2.011 | 2.029 |
| 60 °C, 0.496 bulk zero-flux pressure (kPa), measured 16.157 | 7.289 | 10.870 |

PAS′ improves the 40 °C rich holdout and moves the 60 °C equilibrium pressure toward the measured zero while slightly worsening flux RMSE at 60 °C. At 40 °C the individual training-group matches still fall from 1.85× to 0.40× as loading rises from 0.252 to 0.432. At 60 °C and loading 0.496 neither arm matches the measured slope even at the best sampled 30×. The locked-wheel P0 replay reproduces the archived multiplier to reported precision. There were 998 accepted pressure solves per arm (896 profile and 102 frozen), with PAS′ maximum scaled film residual 1.06 × 10⁻⁸ and elemental flux defect 1.96 × 10⁻⁹ against 10⁻⁶.

[Fit and LOGO](dugas/profile.json) · [Group metrics](dugas_groups.csv) · [Matched flux rows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas_predictions.csv) · [Checks](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas_checks.csv) · [Raw PAS′ film solves](dugas/) · [Raw P0 film solves](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas_p0) · [Archived P0 parity](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas_p0_parity.json) · [MA57 bulk readback](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas/bulk_solver_readback.json) · [Figure PDF](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas_comparison.pdf)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/dugas_comparison.png)

## NCCC absorber cases

The [PAS′ thermodynamic declaration](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/pas_prime_thermodynamics.json) binds the three candidate files through their verified hashes and is selected through the normal column dependencies. Direct liquid-state callers can select the same packet with `ReactiveLiquid(PAS_PRIME)` in the reactive bundle module. The comparison uses the #114 Part 2 and Part 3 wet-feed and solved-state density bases and 96 film cells. The one-bed meshes use 33 nodes for 1C–5C and 65 for 6C–7C. The intercooled meshes use 17 nodes per bed. At fixed rate, the contrast isolates the dataset swap. The refit arm changes both the dataset and the rate selected on Dugas. Each PAS′ pair starts from its own corresponding reduced-film PAS′ solution. #114 supplies every P0 species-film control, with the exact attempt hashes in the summary. The retained K6 control uses the original implicit solved-state density default. The two K6 inputs share the same measured capture.

For intercooled Case 3A, both modeled phases are scored against the same 12 packing taps, whose measured phase is unspecified.

| NCCC case | Measured (%) | P0 capture (%) | PAS′ fixed (%) | PAS′ refit (%) |
| --- | ---: | ---: | ---: | ---: |
| 1C | 97.10 | 97.77 | 97.27 | 97.39 |
| 2C | 92.30 | 93.84 | 92.30 | 92.65 |
| 3C | 89.50 | 88.49 | 85.13 | 85.48 |
| 4C | 88.90 | 89.57 | 86.14 | 86.40 |
| 5C | 86.40 | 90.65 | 87.75 | 88.00 |
| 6C | 60.20 | 72.67 | 67.61 | 68.02 |
| 7C | 76.40 | 73.66 | 68.27 | 68.45 |
| K6 | 59.03 | 78.34 | 72.64 | 72.77 |
| K6-corrected | 59.03 | 71.32 | 65.45 | 65.56 |
| K9 | 55.48 | 64.75 | 61.65 | 61.67 |
| 3A | 81.10 | 93.69 | 89.58 | 89.65 |

| Case | P0 liquid / gas RMSE (K) | PAS′ fixed liquid / gas RMSE (K) | PAS′ refit liquid / gas RMSE (K) |
| --- | ---: | ---: | ---: |
| 1C | 4.53 / 6.55 | 4.55 / 6.57 | 4.61 / 6.62 |
| 2C | 4.47 / 6.36 | 4.41 / 6.34 | 4.46 / 6.37 |
| 3C | 4.69 / 7.02 | 4.52 / 6.94 | 4.55 / 6.96 |
| 4C | 8.36 / 10.33 | 8.09 / 10.13 | 8.13 / 10.16 |
| 5C | 8.66 / 10.11 | 8.49 / 9.98 | 8.54 / 10.02 |
| 6C | 6.36 / 7.04 | 6.20 / 6.92 | 6.22 / 6.94 |
| 7C | 18.56 / 19.12 | 17.68 / 18.28 | 17.69 / 18.30 |
| 3A | 6.04 / 5.91 | 5.41 / 5.28 | 5.34 / 5.22 |

Pooled one-bed capture MAE is 3.34, 3.46 and 3.50 percentage points for P0, PAS′ fixed and PAS′ refit. The paired 35-tap liquid RMSE is 9.20, 8.86 and 8.88 K, respectively, and the gas RMSE is 10.40, 10.11 and 10.14 K. PAS′ reduces the 6C overprediction and increases the 7C underprediction. Across the four intercooled configurations, including both K6 inputs, capture MAE falls from 13.37 points to 8.67 at fixed rate and 8.75 after refitting. The 3A taps improve in both phases.

All 11 reduced-film seeds and 22 PAS′ species-film attempts passed the numerical and physical checks. The species-film arms report MA57 and match the retained control feeds, grids and solver settings apart from the designated rate. Across those attempts, the maximum scaled column residual was 9.18 × 10⁻⁸ and the maximum scaled film elemental flux defect was 4.07 × 10⁻⁸. The largest intercooled energy defect was 4.62 × 10⁻⁷ W and the largest cooler-blend mismatch was 5.68 × 10⁻¹⁴ K.

[Per-attempt checks and capture](summary.csv) · [Tap predictions](temperature_taps.csv) · [Campaign log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/campaign.log) · [One-bed figure PDF](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/nccc_one_bed.pdf) · [Intercooled figure PDF](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/nccc_intercooled.pdf)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/nccc_one_bed.png)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/nccc_intercooled.png)

## Thermodynamic reboiler-duty screen

The [retained three-term method](../../../../stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl/README.md) estimates sensible heating, CO₂ release enthalpy, and water vaporization at the same measured NCCC loading swings and standardized 30 wt% MEA. The headline uses 393 K for the reboiler, 10 K heat-exchanger approach and rich-end binary bubble vapor at the stated pressure. The [complete screen](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper/summary.csv) also retains 5 and 15 K approaches and 383 and 393 K imposed-temperature diagnostics, with pressure mismatches flagged. The vapor calculation uses CO₂ and H₂O. The lean bubble closure is separately recorded. Zhang eNRTL uses the inherited VLE-derived heat method, including its unloaded-liquid reference integral below `α = 0.05`. The Engine still emits the absorber calibration domain advisory above 353.15 K. Upstream standalone qualification supplies the 393.15 K envelope on this basis. The 393.15 K reaction ceiling remains enforced.

The rich-bubble screen closes for all five swings at 1.5, 1.8 and 2.0 bar for all three models. At 2.0 bar, the lean 3C, K9 and 3A endpoints are below 200 kPa at 393.15 K for both ePC-SAFT arms, by 8.5–15.3 kPa. For those rows the retained duty uses only the rich-bubble vapor basis, marked by open symbols. The chart gives equilibrium screening duties in GJ/t CO₂. A coupled stripper with vapor and liquid profiles would be needed to predict plant duty.

| Measured swing | 1.5 bar P0 / PAS′ / Zhang | 1.8 bar P0 / PAS′ / Zhang | 2.0 bar P0 / PAS′ / Zhang |
| --- | ---: | ---: | ---: |
| 3C | 3.93 / 3.65 / 3.84 | 3.80 / 3.56 / 3.73 | 3.73† / 3.51† / 3.68 |
| 6C | 7.12 / 6.40 / 6.52 | 6.68 / 6.09 / 6.19 | 6.46 / 5.93 / 6.02 |
| K6 | 4.52 / 4.24 / 4.38 | 4.39 / 4.14 / 4.28 | 4.32 / 4.09 / 4.22 |
| K9 | 3.82 / 3.56 / 3.75 | 3.70 / 3.47 / 3.65 | 3.63† / 3.43† / 3.60 |
| 3A | 4.09 / 3.78 / 3.97 | 3.94 / 3.67 / 3.85 | 3.86† / 3.61† / 3.79 |

† Lean-end pressure does not close in the qualified temperature bracket.

For every matched swing at 1.5–1.8 bar, the PAS′ duty is lower than P0 by 0.23–0.72 GJ/t CO₂. The largest reduction is for the comparatively narrow 6C swing. The original three-term balance gives a maximum duty closure difference of 7.86 × 10⁻¹⁴ GJ/t for ePC-SAFT and 2.25 × 10⁻⁶ GJ/t for Zhang. The latter comes from evaluating the VLE-derived enthalpy on separate quadrature intervals and is below the 0.01 GJ/t reporting scale. The first attempt applied a 10⁻⁷ GJ/t assertion to Zhang and stopped before writing Zhang rows. The Zhang arm was replayed with the balance reported at duty precision. For the row with the largest difference, using 12, 24 and 48 quadrature points reduces the balance difference from 2.24 × 10⁻⁶ to 3.15 × 10⁻⁷ to 4.12 × 10⁻⁸ GJ/t CO₂, while the total stays 3.28 GJ/t CO₂. [Quadrature check](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper/zhang_quadrature_probe.json). [Initial attempt](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper_first.log) · [Replay](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper.log) · [Inputs and model identities](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper/provenance.json) · [Figure PDF](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/reboiler_duty.pdf)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/reboiler_duty.png)

## 393.15 K absorption enthalpy

The [retained upstream rows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/calorimetry_393K.csv) compare the two exact endpoints to calorimetric interval heats at 393.15 K. The upstream predictions use the retained 17.34 bar system-pressure basis, separate from the duty screen pressures. Vinjarapu's five rows give P0 → PAS′ mean absolute relative error of 5.75% → 3.05%. Kim's seven 2014 rows give 9.96% → 9.18%. Both sets still underestimate the heat magnitude for all 12 measurements. PAS′ improves the overall comparison while increasing the underprediction for the two richest Kim intervals. [Figure PDF](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/absorption_enthalpy_393K.pdf)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/absorption_enthalpy_393K.png)

## Replay and checks

From a fresh checkout run `bash scripts/setup_environment.sh`. Use the issued Engine wheel and point `EPCSAFT_HSL_LIBRARY` to an installed HSL shared library. Export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. To replay, use a fresh sibling run directory, copy the Python files there and run `dugas.py campaign`, `dugas.py campaign --fit-a`, then `columns.py`, each with `uv run --frozen python`. Copy the retained `inputs/P0` and `inputs/calorimetry_393K.csv` into the fresh run directory before running `stripper.py`. Run `summarize.py` and `plot.py` once the calculations finish. `verify_p0.py` recomputes the dataset checksums and P0 comparison from the upstream checkout and writes a new provenance file. Dugas group limits are 360 s. Columns use 600 s for the 33-node meshes and 900 s for 65-node and three-bed meshes. Four simultaneous jobs each use a single numerical thread. The [solver settings and control inputs](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/run_context.json) records the wheel, settings, and control inputs. Column species-film attempt files are compressed losslessly after the campaign.

Seven focused tests and the final Engine integration check passed. A fresh replay from the retained P0 and PAS′ packets reproduced all 405 duty and diagnostic rows exactly. The repository check passed the retained study checks and stopped at bibliography freshness. The tracked bibliography matches the base commit, and its checksum differs from the current Zotero export. The separate full pytest run passed all 515 tests and 9 subtests.

[Focused tests](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/pytest.log) · [Final Engine integration](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/engine_integration.log) · [Duty snapshot replay](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/stripper_snapshot_check.log) · [Repository check](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/repository_check.log) · [Bibliography evidence](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/bibliography_check.log) · [Full pytest](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue120_pas_prime_absorber/full_pytest.log)

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
