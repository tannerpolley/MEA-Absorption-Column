# Independent Dugas calibration and one-bed NCCC predictions

[Issue #118](https://github.com/tannerpolley/MEA-Absorption-Column/issues/118)
fits the forward-rate multiplier independently for the Zhang and Local6 six-species
eNRTL films. Dugas Appendix C provides 48 wetted-wall settings at 40 and 60 °C
and 7 mol MEA/kg water. Six temperature–loading groups at 0.252, 0.351 and
0.432 mol/mol enter the fit. The two 0.496 mol/mol groups and NCCC 1C–7C
are predictions conditional on the calibrated multiplier and the adopted closures.

## Comparison basis

The Dugas profile uses the 24-cell stationary-frame film, the same loaded
ionic diffusivities, Luo neutral diffusivities with fixed-background thermodynamic
factors, Putta and Gondal channels, and wet-gas material balance as the prior
slope fit. The fit minimizes equal-weight squared relative slope error in the
six training groups. PCHIP interpolation in log multiplier gives the continuous
profile. At each frozen optimum, measured inlet and outlet wet pressures and
the bulk equilibrium fugacity anchor the flux interpolation.

The NCCC comparisons use the twelve-state conserved formulation with
trapezoidal collocation, 33 axial nodes for 1C–5C and 65 for 6C–7C, 96 film
cells, and the exact #115 Part B direct molar feeds. Each new column run uses an
accepted #115 enhancement-reference seed. The retained Fit A species films from
#21 and fixed-rate eNRTL species films from #115 are the controls. The
seven-case and six-case summaries use 35 and 30 temperature taps per phase,
respectively. The six-case summary separates Case 7C, which remains open in #105.

## Dugas calibration and held-out flux

| Liquid | Fitted κ | Leave-one-group-out range | Training slope relative RMS error | Training flux RMSE (mmol m⁻² s⁻¹) |
|---|---:|---:|---:|---:|
| Fit A (#111) | 0.5902 | 0.5137–0.6964 | 12.92% | 0.417 |
| Zhang | 5.3577 | 4.8329–5.9172 | 9.90% | 0.265 |
| Local6† | 6.5747 | 5.9261–7.3312 | 10.33% | 0.133 |

† Local6 has a Gibbs–Duhem residual up to 0.10.

Both eNRTL optima and all leave-one-group-out estimates lie strictly within the
23-rate profile. The fitted values exceed the #111 upper bound of 3.0. Zhang
and Local6 require 9.08 and 11.14 times the Fit A rate multiplier, close to the
high ends of their training-state squared transfer-Henry ratios of 5.95–8.99
and 7.26–11.00. The higher Henry coefficient reduces flux at a given pressure
driving force. A larger forward-rate multiplier compensates in the fast-reaction
regime, where the slope scales approximately as √κ/H for fixed diffusivity and
apparent kinetics. The multiplier also absorbs free-MEA differences and other
effects within the film.

Separate slope fits at 40 °C fall from 11.80 to 3.89 for Zhang and 14.37 to
4.58 for Local6 over the training loadings. At 60 °C the minimum group rates
occur at 0.351 (4.78 and 6.08) and rise at 0.432 (10.58 and 14.44).
The pooled multiplier therefore averages different loading responses.

| Liquid | Temperature | Slope error | Flux RMSE (mmol m⁻² s⁻¹) | Flux RMSE / measured RMS |
|---|---:|---:|---:|---:|
| Fit A (#111) | 40 °C | +12.9% | 0.804 | 146.2% |
| Zhang | 40 °C | −12.8% | 0.500 | 91.0% |
| Local6† | 40 °C | −8.7% | 0.280 | 51.0% |
| Fit A (#111) | 60 °C | −45.0% | 2.011 | 50.4% |
| Zhang | 60 °C | −56.9% | 2.322 | 58.2% |
| Local6† | 60 °C | −53.2% | 2.290 | 57.4% |

† Local6 has a Gibbs–Duhem residual up to 0.10. Both groups in this table
have 0.496 mol CO₂/mol MEA and were held out of calibration.

Both eNRTL liquids improve the 40 °C holdout flux RMSE and worsen it at 60 °C.
At the 100× sampled rate, the 60 °C holdout slopes still fall 47.7% (Zhang)
and 43.1% (Local6) below Dugas. This is a mismatch on the sampled holdout. The
six-group training objectives attain identifiable interior minima.

All 2,984 standalone pressure solves met the residual and conservation limits.
The largest Newton residual was 9.95 × 10⁻⁹ and the largest scaled conservation
defect was 7.95 × 10⁻¹¹. All eight bulk states per liquid were in the validated
box, and the largest equilibrium residual was 3.82 × 10⁻¹³. Turning Gondal off
at the fitted rates changed Dugas slopes by at most 0.043% (Zhang) and 0.054%
(Local6).

[Dugas flux comparison](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/dugas_comparison.png)

## NCCC capture and axial temperature

| Cases | Liquid and rate | Capture MAE (pp) | Capture bias (pp) | Liquid tap RMSE (K) | Vapor tap RMSE (K) |
|---|---|---:|---:|---:|---:|
| 1C–7C | Fit A, 0.5902 | 3.337 | +2.266 | 9.199 | 10.396 |
| 1C–7C | Zhang, 0.5902 | 11.915 | −11.915 | 7.686 | 8.922 |
| 1C–7C | Zhang, 5.3577 | 3.960 | +0.177 | 8.423 | 9.573 |
| 1C–7C | Local6†, 0.5902 | 13.970 | −13.970 | 7.663 | 8.987 |
| 1C–7C | Local6†, 6.5747 | 3.864 | +0.248 | 8.422 | 9.653 |
| 1C–6C | Fit A, 0.5902 | 3.437 | +3.100 | 6.427 | 8.073 |
| 1C–6C | Zhang, 0.5902 | 11.153 | −11.153 | 4.782 | 6.595 |
| 1C–6C | Zhang, 5.3577 | 3.094 | +1.733 | 5.739 | 7.328 |
| 1C–6C | Local6†, 0.5902 | 13.277 | −13.277 | 4.718 | 6.669 |
| 1C–6C | Local6†, 6.5747 | 2.859 | +1.938 | 5.768 | 7.465 |

† Local6 has a Gibbs–Duhem residual up to 0.10.

Recalibration cuts the seven-case capture MAE by 7.96 pp for Zhang and
10.11 pp for Local6. Both models retain lower temperature RMSE than Fit A
after calibration, while their tap RMSEs rise relative to the fixed-rate
controls. Fit A has the lowest seven-case capture MAE. Both recalibrated models
beat Fit A on capture MAE in the six-case comparison. Within that subset Local6
has the lower capture MAE and Zhang has the lower vapor tap RMSE. The opposite
rankings, the weaker 60 °C Dugas holdout and the large multipliers support a
conditional comparison.

[NCCC capture and temperature comparison](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/nccc_capture_temperature.png)

## Numerical checks

### Gondal and grid sensitivity

| Liquid | Check | Δ capture (pp) | Max liquid tap shift (K) | Max vapor tap shift (K) |
|---|---|---:|---:|---:|
| Zhang | 3C, Gondal off | −0.00594 | 0.00215 | 0.00212 |
| Zhang | 7C, Gondal off | −0.01199 | 0.00340 | 0.00340 |
| Local6† | 3C, Gondal off | −0.00727 | 0.00270 | 0.00267 |
| Local6† | 7C, Gondal off | −0.01501 | 0.00377 | 0.00376 |
| Zhang | 3C, 65 nodes and 96 cells | +0.00588 | 0.02034 | 0.02146 |
| Zhang | 3C, 33 nodes and 192 cells | +0.00362 | 0.00076 | 0.00076 |
| Local6† | 3C, 65 nodes and 96 cells | +0.00610 | 0.01591 | 0.01690 |
| Local6† | 3C, 33 nodes and 192 cells | +0.00398 | 0.00074 | 0.00073 |

† Local6 has a Gibbs–Duhem residual up to 0.10.

The 7C capture shifts exceeded the 0.01 pp Gondal sentinel trigger. The expanded
1C–7C check found maximum changes of 0.0120 pp and 0.00372 K for Zhang and
0.0150 pp and 0.00461 K for Local6. The two 3C refinements and the full Gondal
check stay below 0.05 pp and 0.10 K. The axial refinement does give tap shifts
above 0.01 K, so the 65-node result matters at that finer reporting scale.

### Acceptance and provenance

All 32 MA57 column solves passed residual, conservation, original bound and
outlet CO₂ checks. The maximum scaled column residual was 2.05 × 10⁻⁸ and
the largest scaled conservation defect was 1.88 × 10⁻⁹ across the independently
reconstructed water-inclusive elemental face fluxes. Zero of 590 retained
primary bulk states fell outside the validated eNRTL domain. The evaluator
counted 7,572 Zhang and 7,675 Local6 visits outside its validation box during
the primary column calculations, including solver trials. Those counts are
distinct from accepted bulk states.

Two accepted #115 seeds, 2C Zhang and 7C Local6, had missing dependency
metadata in their recovered endpoint records. Their hash-matched original
checkpoints supplied the asset manifests. The original seed and checkpoint
records remain in #115. The restored copies retain the accepted profiles
unchanged and pass the regular column admission checks.

The default CasADi outer solver selected MUMPS even with the Engine HSL
environment variable set. The final isolated workers explicitly select MA57.
All 14 paired primary predictions agree between the two linear solvers to
within 1.6 × 10⁻¹⁰ pp capture and 1.0 × 10⁻⁹ K at the taps. The full column
solves dominate the compute campaign. Reusing the 16 #115 seeds and the three
retained controls avoids re-solving them.

The focused film checks passed all 9 tests, the final Engine integration
check passed, the retained #111 slope profile replayed exactly for all old
keys and the repository check passed all 511 tests.

## Interpretation limits

Local6 freezes permittivity, molar volume and ionic charge fractions in its
activity-coefficient derivatives. Its Gibbs–Duhem residual reaches 0.10, which
limits interpretation of VLE loading heat as a Gibbs-derived enthalpy and can
affect film activity-gradient consistency. This limitation applies to every
table and figure in this study.

Fit A and eNRTL jointly differ in liquid calorics (EOS native enthalpy and VLE
loading heat), liquid density (solved-state and correlation density), and film
speciation (nine and six species). Only the within-eNRTL comparison isolates the
impact of calibrating the multiplier on this basis. The rankings concern these
one-bed pilot cases and the retained transport, kinetics, density and caloric
choices.

HSL, a collection of Fortran codes for large-scale scientific computation.
https://www.hsl.rl.ac.uk/

## Reproduction and evidence

From the repository root, use the pinned environment and export
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
Set `EPCSAFT_HSL_LIBRARY` to the installed HSL library. From the repository
root, invoke this directory's `run.py dugas`, `run.py nccc`,
`summarize.py` and `plot.py` via `uv run --frozen python` with
repository-relative script paths. To reproduce
the triggered expansion, run `run.py nccc --checks gondal-off --cases 1C 2C 4C 5C 6C`
before summarizing. The run script accepts up to four single-thread workers.

[Provenance](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/provenance.json) binds the input table to #114 and gives the wheel,
control and seed identities. The group records and companion pressure-solve logs
are in [dugas](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/dugas). [Dugas group scores](dugas_groups.csv) and
[predictions](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/dugas_predictions.csv) include both 0.496 holdouts and the
Gondal-off check. [Cases](cases.csv), [taps](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/taps.csv),
[attempts](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/attempts.csv), and [sensitivities](sensitivities.csv) tie each column
result to its full compressed record. [Previous attempts](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/previous_attempts)
retain launch refusals, seed admission refusals and comparison runs.
