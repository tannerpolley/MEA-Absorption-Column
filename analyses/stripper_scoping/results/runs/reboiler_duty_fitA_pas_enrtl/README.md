# Reboiler-duty scoping for 30 wt% MEA

At a 393 K reboiler temperature and a 10 K exchanger approach, the
rich-side equilibrium vapor estimate gives **3.44–6.68 GJ/t CO₂** across
five measured NCCC loading swings. Case 6C has the largest duty for all
three models.

The small working capacity of 6C raises solvent heating to about 2.2 GJ/t,
and its low rich loading raises steam duty to 1.68–2.51 GJ/t. Provisional PAS gives
lower totals than Fit A by 0.19–0.59 GJ/t over the ten matched conditions.
The main difference is the predicted water-to-CO₂ ratio in the vapor. Zhang's
higher desorption heat offsets much of its lower steam duty relative to Fit A.

## Measured loading swings

The 2017 cases use the measured absorber inlet and outlet loadings. The 2014
cases use the measured absorber inlet and stripper rich-inlet loadings. The
reported compositions are retained in [nccc_swings.csv](nccc_swings.csv).
All calculations use 30 wt% MEA on the unloaded basis, including cases whose
reported percentages differ from 30 wt%.

| NCCC case | Lean loading | Rich loading | Fit A 1.8 / 2.0 bar | Provisional PAS 1.8 / 2.0 bar | Zhang 1.8 / 2.0 bar |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3C | 0.250 | 0.470 | 3.80 / 3.73 | 3.57 / 3.52 | 3.73 / 3.68 |
| 6C | 0.310 | 0.390 | 6.68 / 6.46 | 6.09 / 5.93 | 6.19 / 6.02 |
| K6 | 0.347 | 0.469 | 4.39 / 4.32 | 4.16 / 4.10 | 4.28 / 4.22 |
| K9 | 0.239 | 0.474 | 3.70 / 3.63 | 3.49 / 3.44 | 3.65 / 3.60 |
| 3A | 0.240 | 0.460 | 3.94 / 3.86 | 3.68 / 3.63 | 3.85 / 3.79 |

Loadings are in mol CO₂/mol MEA and duties in GJ/t CO₂. Raising the exchanger
approach from 5 to 15 K raises the estimate by 0.75–2.22 GJ/t over the NCCC
swings.

At the 10 K approach, going from 1.8 to 2.0 bar lowers the rich-side steam
estimate enough to reduce total duty by 0.05–0.22 GJ/t on this basis.
The full decomposition, approach sensitivity, and separate fixed-temperature
screens are in [summary.csv](summary.csv).

[NCCC duty breakdown PNG](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/stripper_scoping/issue127-pre-cleanup/analyses/stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl/reboiler_duty_breakdown.png) · [PDF](reboiler_duty_breakdown.pdf)

## Lean loading and calorics

At a fixed rich loading of 0.48, the rich-side steam term is independent of lean
loading by construction. The total rises in all six model–pressure
combinations because shrinking working capacity raises the sensible heat
per tonne faster than the mean desorption heat falls.

| Model | Duty at lean loading 0.15 | Duty at lean loading 0.30 |
| --- | ---: | ---: |
| Fit A | 3.38 | 3.76 |
| PAS | 3.21 | 3.57 |
| Zhang | 3.39 | 3.71 |

These endpoint duties are in GJ/t CO₂ at 2.0 bar.

An interior optimum remains unresolved. At the lean-side bubble point the
equilibrium water/CO₂ ratio increases as the solvent becomes leaner, but
12 of 24 sweep states fall short of the specified pressure at both
bracket endpoints, with upper-end pressure deficits of 0.57–24.79 kPa at
393.15 K. The lean-side ratio characterizes a different location in the
stripper and cannot represent the rich-side product vapor. The lean-side
pressure defects and available bubble-point ratios are retained in
[lean_loading_sweep.csv](lean_loading_sweep.csv).

For the NCCC swings, six of 30 lean states fall short at the upper
bracket. These are the Fit A and PAS rows at 2.0 bar for 3C, K9 and 3A.

The [differential-heat ledger](differential_heats.csv) gives positive heat
released, −ΔH of absorption, at 313, 353, 373, 383 and 393 K on eight loading
points. At 393 K and 2.0 bar, Zhang gives the largest differential heat at
loadings 0.25 and 0.48.

Three same-loading-interval comparisons with the 120 °C calorimeter show that
updating the ePC-SAFT VLE parameters leaves most of the Fit A heat deficit.
The calorimeter points are heat per mole of CO₂ over additions. The model
values integrate over the corresponding retained loading intervals. The
calorimeter comparison uses the study's 2.0 bar liquid reference.
[Kim and Svendsen 2007, Table 1](https://doi.org/10.1021/ie0616489).

| Loading interval | Measured | Fit A | Provisional PAS | Zhang |
| --- | ---: | ---: | ---: | ---: |
| 0.228–0.271 | 2.55 | 2.03 | 2.08 | 2.30 |
| 0.339–0.390 | 2.40 | 1.94 | 1.95 | 2.12 |
| 0.439–0.489 | 1.84 | 1.64 | 1.61 | 1.76 |

Heats are in GJ/t CO₂. Fit A falls short by 0.20–0.52 GJ/t in these three
intervals. The disparity is a caloric comparison at the studied loadings,
with no correction applied to the duty calculation.

[Lean loading and calorics PNG](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/stripper_scoping/issue127-pre-cleanup/analyses/stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl/lean_loading_optimum.png) · [PDF](lean_loading_optimum.pdf)

## Thermodynamic basis

For each mole of MEA, the solvent contains 7.91 mol of water and loses
Δα = αᵣ − αₗ moles of CO₂. All terms in joules per mole of MEA are divided
by Δα and converted with 44.009 g/mol CO₂ to GJ per metric tonne. The
enthalpy terms refer to their respective solvent states and use a consistent
CO₂ gas reference within each model.

- **Sensible heat.** Evaluate the extensive liquid enthalpy difference at rich
  loading between the reboiler and the exchanger outlet, with an outlet
  temperature of Tᵣₑᵦ − ΔTₕₓ. Fit A and PAS use Engine SystemEnthalpy. Zhang
  uses the repository's unloaded solvent enthalpy correlations and CO₂ vapor
  reference plus the loading correction from the integrated VLE heat.
- **Desorption.** At the reboiler temperature and fixed solvent water inventory,
  add the ideal-gas CO₂ enthalpy of Δα to the lean liquid enthalpy and subtract
  the rich liquid enthalpy for Fit A and PAS. The differential desorption
  heat is gas enthalpy minus the equilibrated liquid partial enthalpy. For
  Zhang integrate +RT² ∂ln(f*CO₂)/∂T at fixed loading, using a 0.001 K central
  difference and a second-order backward difference at 393.15 K. The
  integration uses 12-point Gauss–Legendre quadrature.
- **Water vaporization.** Use the rich-side ideal binary bubble point
  (p*CO₂ + p*H₂O = P) at each assigned pressure. Treat the EOS liquid
  fugacities as equilibrium partial pressures in an ideal vapor. Use the
  Zhang CO₂ fugacity and water activity times the repository saturation
  pressure correlation. The rich vapor ratio p*H₂O/p*CO₂ times the pure-water
  saturation latent heat is the minimum-steam proxy per mole of CO₂. The
  latent heat is linearly interpolated between retained saturation values.
  [NIST WebBook, thermophysical properties of water](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=4).

This is an equilibrium thermodynamic screen with a common hot liquid
temperature and a model-specific rich-side vapor temperature. The bubble
temperatures range from 369.27 to 387.34 K over the two campaigns. The
ratio estimates favorable equilibrium steam demand at the rich end, with
fixed solvent water inventory and an incremental latent duty for each
mole of water carried into the product vapor. The estimate omits MEA in
the vapor, nonideal vapor fugacity, heats of water dilution and reflux,
heat losses, pressure drop, finite transfer driving forces, and the
coupled column and exchanger profiles. It is a scoping estimate for
thermodynamic comparison. A rate-based stripper could shift both the
duties and the lean-loading trade-off.

The 383 and 393 K isothermal rows retain the same liquid and vapor
temperature for each applied pressure. All such rich states miss binary
pressure closure. For the NCCC cases, the defects span −33 to +171 kPa
at 383 K and +54 to +405 kPa at 393 K. Those ratios remain diagnostic
property comparisons and the main tables and plots use pressure-closed
rich states. The 2.0 bar lean-side missing points are bounded by the
declared reaction correlations and wheel temperature domain.

## Verification and provenance

- All 54 rich-side bubble points passed the 0.02 Pa pressure closure check.
  The enthalpy-balance defect was below 0.00001 GJ/t CO₂. Zhang's 12- versus
  24-point integration was checked for the narrow 6C swing at 2.0 bar and
  15 K approach with a 0.001 GJ/t comparison limit.

- The [state ledger](equilibrium_states.csv) gives the native equilibrium
  residual for each model and state. The formulations use different
  residual definitions and each model's maximum was below 2 × 10⁻¹².

- The Zhang v0.1.0 box is 293.15–393.15 K, loading 0.05–0.60, and 15–40 wt%
  unloaded MEA. All reported endpoints are within this box. The ledger
  marks 544 of 3953 evaluations below loading 0.05, all quadrature or
  derivative evaluations for the sensible enthalpy's unloaded reference.
  Holding the differential heat constant below 0.05 at its boundary value
  changed the sensible term by at most 0.0013 GJ/t in a sensitivity check
  over the study's temperatures, approaches and loading swings.
  Fit A and PAS carry the packet's 313.15–353.15 K working interval in the
  domain flag. Their stripper-temperature values are extrapolations within
  the reaction correlations' temperature limits.

- The comparison uses the pinned ePC-SAFT 0.1.2 and mea_enrtl 0.1.0
  wheels with single-thread numerical libraries. The public Zhang preset
  is named `zhang_que_chen_2011`. PAS is the retained provisional,
  unadopted packet. Issue #450 closed on December 4, 2026, and the packet
  remains unadopted. [Amine-Thermodynamics #450](https://github.com/tannerpolley/Amine-Thermodynamics/issues/450).

Exact wheel identities, input hashes, calorimeter row source, and the
water saturation query are in [provenance.json](provenance.json).

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

From the repository root, reproduce the run and figures with the frozen
environment.

```bash
run=analyses/stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl
mkdir -p .tmp_local
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 180 uv run --frozen python "$run/run.py" >.tmp_local/reboiler_duty.log 2>&1
uv run --frozen python "$run/plot.py"
uv run --frozen pytest -q "$run/test_study.py"
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```

The [runner](../../../scripts/reboiler_duty_fitA_pas_enrtl/run.py) writes to
`.pse-runs/stripper_scoping/reboiler_duty_fitA_pas_enrtl`. The
[renderer](../../../scripts/reboiler_duty_fitA_pas_enrtl/plot.py) uses the retained
CSV tables and writes figures to the same scratch directory.
