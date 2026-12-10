# Issue 114 · Provisional PAS sensitivity across NCCC 1C–7C

## Capture and temperature

PAS lowers predicted capture in all seven cases. At the same 0.5902× multiplier the drop spans 0.51–5.26 percentage points. Refitting the rate to 0.6430× recovers 0.11–0.36 points, leaving a 0.41–5.10-point drop versus Fit A. The fixed-rate contrast includes the effects of changing thermodynamics throughout the column and film.

| NCCC case | Axial nodes | Observed capture (%) | Fit A 0.5902× (%) | PAS 0.6430× (%) | PAS 0.5902× (%) |
|---|---:|---:|---:|---:|---:|
| 1C | 33 | 97.10 | 97.77 | 97.37 | 97.26 |
| 2C | 33 | 92.30 | 93.84 | 92.60 | 92.28 |
| 3C | 33 | 89.50 | 88.49 | 85.41 | 85.10 |
| 4C | 33 | 88.90 | 89.57 | 86.33 | 86.10 |
| 5C | 33 | 86.40 | 90.65 | 87.93 | 87.71 |
| 6C | 65 | 60.20 | 72.67 | 68.03 | 67.67 |
| 7C | 65 | 76.40 | 73.66 | 68.57 | 68.41 |

| Metric | Fit A 0.5902× | PAS 0.6430× | PAS 0.5902× |
|---|---:|---:|---:|
| Capture MAE across seven cases (pp) | 3.34 | 3.49 | 3.45 |
| Liquid RMSE across 35 taps (K) | 9.20 | 8.89 | 8.87 |
| Gas RMSE across 35 taps (K) | 10.40 | 10.15 | 10.13 |

The refitted PAS rate improves the capture errors in 1C, 2C, 5C and 6C and worsens them in 3C, 4C and 7C. The 6C overprediction falls from 12.47 to 7.83 points, while the 7C underprediction grows from 2.74 to 7.83 points. Across all taps, PAS with the refitted rate reduces temperature RMSE by 0.30 K for liquid and 0.25 K for gas. In 7C, the liquid peak moves from 350.29 K at 0.854 of the packing height to 348.99 K at 0.817. The refitted PAS liquid still exceeds the four non-inlet 7C tap readings by 16.65–24.61 K. [Comparison plot](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/comparison.png).

## Comparison basis

Fit A is the adopted reference. PAS is an exploratory parameter set from Amine-Thermodynamics #450, which remained open when this campaign ran. Its fit-gradient and phase-stability checks are open, and three interaction coefficients sit on bounds. [Upstream fit](https://github.com/tannerpolley/Amine-Thermodynamics/issues/450) · [Retained Dugas calibration](../issue114_pas_dugas/README.md).

All arms use the twelve-state species-resolved film, the retained #21 wet gas and solvent feeds, native total enthalpy, and solved-state liquid density. The axial mesh uses cosine-clustered trapezoidal collocation with 33 nodes for 1C–5C and 65 for 6C–7C. The species film uses 96 cells in all arms. Fit A uses a multiplier of 0.5902×. PAS is evaluated at 0.5902× to isolate the thermodynamics change and at 0.6430× to measure the effect of the Dugas slope refit conditional on PAS. The campaign uses the stated four-decimal multipliers, including for the Case 3C replay. [#21 candidate basis](../../../../solver_cost/results/runs/issue21_38fba6d4_7case/README.md).

Both PAS arms share a PAS reduced-film seed on their case mesh. The separate 3C refinement repeats the PAS refitted-rate arm at 65 nodes with a matching 65-node reduced-film seed. The Fit A controls generate their own seeds on the same Engine and are compared with the seven retained #21 candidate solutions.

The PAS declaration points to the original parameter, reaction and caloric files with identical SHA-256 values. It identifies the pinned Engine commit `38fba6d496b64f932c3235359f86fc4ffa7393cf` and wheel SHA-256 `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. The seven PAS transport declarations preserve each #21 case's transport settings and bind them to that PAS declaration. [PAS thermodynamics declaration](inputs/pas_thermodynamics.json).

## Mesh sensitivity and numerical checks

Refining the 3C PAS refitted-rate run from 33 to 65 axial nodes increases capture by 0.0068 points, from 85.4087% to 85.4155%. The largest tap changes are 0.016 K in liquid and 0.017 K in gas. The liquid and gas node peaks decrease by 0.036 K and 0.033 K. The mesh effect on capture is small compared with the 3.08-point PAS–Fit A difference at 33 nodes.

All seven Fit A controls match the #21 case inputs, meshes, capture and tap temperatures. All three 33-node 3C captures agree with the archived Dugas extension at its reported precision of 0.01 percentage points. The seven nominal cases match across arms in wet feeds, column model, grid and solver settings apart from the selected rate multiplier, with each arm using its declared thermodynamics. [Retained 3C captures](../issue114_pas_dugas/case_3c.csv) · [Parity and mesh checks](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/summary.json).

All 37 solves passed, including 22 species-film solves and 15 reduced-film seeds. The largest scaled column residual was 9.0 × 10⁻⁸ against 10⁻⁷. The largest scaled film defect was 4.2 × 10⁻⁸ against 10⁻⁶. The largest column elemental drift was 1.8 × 10⁻⁷ mol/s, and the largest energy drift was 2.7 × 10⁻⁵ W (4.3 × 10⁻¹¹ on the column energy scale). The largest dimensional film elemental flux defect was 2.8 × 10⁻⁸ mol m⁻² s⁻¹. The 7C fixed-rate solve passed with its original matched PAS reduced seed in 214 s. No solve needed a restart. [Campaign log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/campaign.log) · [Per-attempt diagnostics](summary.csv).

The species-film Jacobian evaluations accounted for about 76% of the summed wall time of the 22 species solves. Sharing seeds across PAS rates and restricting refinement to 3C contain the work while preserving the matched comparison. The pinned-wheel final integration check passed, and the focused pytest suite passed 22 tests. [Engine integration](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/engine_integration.log) · [Pytest](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/pytest.log).

## Scoring and records

Capture MAE gives equal weight to the seven observed capture values. The liquid and gas temperature RMSEs each use the same 35 reported temperatures, five per case, with linear interpolation from each phase's axial profile to the reported tap height. These are two comparisons against the same tap observations. Peak temperatures and locations refer to the highest retained node for each phase. Height is measured upward from the gas inlet.

The attempt CSV and JSON record the configuration and acceptance of each solve, including seed solves. They retain the original-equation residual, dimensional and scaled column conservation defects, film elemental flux and charge defects, predicted capture, and both phase peak temperatures and locations. Film defects apply to species-resolved solves. Column elemental defects are derived from the conserved CO₂ and water drift with conserved MEA and fixed inert flows. The tap CSV retains each interpolation and its observation. [Attempt CSV](summary.csv) · [Summary JSON](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/summary.json) · [Tap CSV](temperature_taps.csv).

The observations come from the retained #109 comparisons. [Capture observations](../../../../nccc_validation/results/runs/issue109_twelve_state/capture_comparison.csv) · [Temperature observations](../../../../nccc_validation/results/runs/issue109_twelve_state/tap_temperatures_n65.csv).

The first transport preflight stopped at `AssertionError: 1C` before launching a solve. The attempted substitution carried over the 3C branch initialization policy. The declaration comparison also showed distinct solvent mass fractions for 6C and 7C. Binding each case's own #21 transport declaration to PAS corrects that mismatch. The archived 3C PAS transport declaration matches the #21 3C declaration apart from the thermodynamics links. [Preflight log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case/transport_preflight.log).

## Reproduction

Render the retained tables from the current checkout with
`uv run --frozen python analyses/species_film/scripts/issue114_pas_nccc_7case/plot.py`.
The source calculations and their full run inputs are in the
[archive checkout](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_nccc_7case).

From the repository root, use a new output directory for a replay.

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
study=analyses/species_film/results/runs/issue114_pas_nccc_7case
out="${study}_replay"
mkdir -p "$out"
uv run --frozen python "$study/run.py" --output "$out" --workers 2 >"$out/campaign.log" 2>&1
uv run --frozen python "$study/summarize.py" --output "$out"
uv run --frozen python "$study/plot.py" --output "$out"
```

The case runner uses isolated workers and a wall limit of 600 s at 33 nodes and 1,200 s at 65 nodes. The larger mesh is confined to 6C, 7C and the 3C check. Sharing the reduced seed across PAS rates avoids an extra reduced solve per case.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

The exploratory comparison awaits independent review and investigator promotion.
