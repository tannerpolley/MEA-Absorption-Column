# Exploratory Shahid R2 gas CO₂ profile

The absorber calculation predicts **45.6% CO₂ removal** on the paper's mole-fraction basis, **10.2 percentage points below** Shahid et al.'s 55.8%. The endpoint is 20.9 mol% CO₂ against 17.0 mol% measured. The calculated CO₂ exceeds every downstream reading, with 8.1 percentage points RMSE over the six comparison taps and a largest error of 11.1 points at 0.68 m. The inlet reading sets the feed. [Shahid et al. (2021), Table 3 and Eq. 1](https://doi.org/10.1016/j.jngse.2021.103829)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/mdea_shahid_r2/issue127-pre-cleanup/analyses/mdea_shahid_r2/results/runs/issue102_exploratory_r2/profile.png)

| Depth from gas outlet (m) | Table 3 CO₂ (mol%) | Predicted dry CO₂ (mol%) | Prediction minus Table 3 (pp) |
|---:|---:|---:|---:|
| 0.00 | 17.0 | 20.9 | +3.9 |
| 0.34 | 22.9 | 32.6 | +9.7 |
| 0.68 | 26.5 | 37.6 | +11.1 |
| 1.02 | 28.8 | 38.3 | +9.5 |
| 1.36 | 31.2 | 38.3 | +7.1 |
| 1.70 | 33.7 | 38.3 | +4.6 |
| 2.04 | 38.5 | 38.5 | Feed |

The calculation reproduces the paper's removal definition `100(1 − y_out/y_in)` and uses the same basis across the taps. Applying the definition to the tabulated endpoints gives 55.84%. Using the model's wet mole fractions gives 45.7%. The model's removal based on inlet and outlet CO₂ **molar flow** is 57.7%, a different observable.

## Sensitivity

| One-at-a-time variation | Inputs | Mole-fraction removal (%) |
|---|---|---:|
| Common feed temperature | 298.15 K / 308.15 K | 48.3 / 42.9 |
| Lean CO₂ loading | 0.001 / 0.10 mol/mol | 46.0 / 41.4 |
| Camacho kinetic multiplier | 0.5 / 2.0 | 45.6 / 45.6 |
| Effective interfacial area multiplier | 0.75 / 1.25 | 45.6 / 45.6 |

The eight-variant span is **41.4–48.3% removal**. All variants overpredict CO₂ at all six downstream taps. The kinetic and area perturbations shift the shape with little change to outlet removal. Changing effective area by ±25% gives 30.1–34.5 mol% at 0.34 m. The shaded range combines the selected variations using piecewise-linear interpolation of the computed nodes.

The baseline approaches equilibrium across much of the lower bed in the adiabatic calculation. At 1.36 m from the outlet, the 348.2 K liquid has 13.28 bar CO₂ fugacity against 13.31 bar in the gas and a flux of 1.74 × 10⁻⁵ mol/(m²·s), compared with a peak of 0.0146 mol/(m²·s). A fixed-composition property evaluation at 303.15 K gives 0.60 bar instead of 13.28 bar for that liquid composition. This establishes the thermal effect on the calculated driving force. The actual R2 axial temperatures and heat loss, lean loading, moisture basis, and packing transfer constants are unrecovered. The adopted correlations also extrapolate, notably the Camacho and Alvarez temperature ranges and Weiland's rich-end loading range. The result is an exploratory discrepancy under the stated inputs. [Basis and provenance](basis.md)

## Calculation and checks

The study uses the #85 conservative bulk balances and the pinned Engine with the retained B1 liquid. It eliminates holdup with the existing correlation and closes the CO₂ gas and liquid films with a bracketed interface fugacity. Water uses the gas-film law. The solver matches prescribed inlet flows, temperatures and gas-inlet pressure with scaled sparse Newton iterations on conservative trapezoidal cells. It retains molar and energy conservation, and pressure drop. The numerical axial coordinate increases from the gas inlet. The comparison uses the publication's depth increasing from the gas outlet.

All eight sensitivity cases and three baseline meshes converged. Refining 35 to 69 nodes changes the largest tap by 0.028 percentage points and removal by 0.001 points. Baseline cell balance residuals and independent charge, component, and film checks are recorded in [comparison.json](comparison.json). The calculated pressure drop is 0.69 Pa. The frozen Engine integration check passed. The four focused pytest modules passed 42 tests, with one warning from the invalid-input transport probe. A final baseline replay starts from the 35-node result and reproduces the retained 69-node profile. No R2 outlet or internal reading was used to choose transfer coefficients or kinetics.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Files and replay

- [basis.md](basis.md) records source identities, approximations and the adopted physical basis. [shahid_table3.csv](shahid_table3.csv) owns the transcribed values.
- [profile.csv](profile.csv), [sensitivity.csv](sensitivity.csv) and [comparison.json](comparison.json) retain the comparison, sweep, refinement, and equilibrium diagnostic.
- [run_r2.py](../../../scripts/issue102_exploratory_r2/run_r2.py) solves one case. [compare.py](../../../scripts/issue102_exploratory_r2/compare.py) produces the result tables and graphic from the retained profiles and can repeat the fixed-composition property check.
- [attempts/](attempts/) contains profile states, residuals, diagnostics and execution logs. The preflights retain two declaration errors fixed at input materialization and the initial Engine integration check that detected a direct import. The short broad pytest attempt stopped in the fourth MEA replay when the outer 180 s limit expired. The record retains three accepted solves and the fourth stopping point. No R2 profile solve timed out.

From the repository root, run through the frozen environment. The exact solver labels below refer to newly generated files and leave the retained attempts untouched.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=analyses/mdea_shahid_r2/scripts/issue102_exploratory_r2
output=.pse-runs/mdea_shahid_r2/issue102_exploratory_r2

timeout 185s uv run --frozen python -u "$run/run_r2.py" baseline \
  --label replay_mesh1 --wall-limit-s 175 > "$output/attempts/replay_mesh1.log" 2>&1
timeout 185s uv run --frozen python -u "$run/run_r2.py" baseline \
  --label replay_mesh2 --refinement 2 --seed "$output/attempts/replay_mesh1.json" \
  --wall-limit-s 175 > "$output/attempts/replay_mesh2.log" 2>&1
timeout 185s uv run --frozen python -u "$run/run_r2.py" baseline \
  --label replay_mesh4 --refinement 4 --seed "$output/attempts/replay_mesh2.json" \
  --wall-limit-s 175 > "$output/attempts/replay_mesh4.log" 2>&1
for name in cold_inlets warm_inlets low_loading high_loading slow_kinetics fast_kinetics less_area more_area; do
  timeout 185s uv run --frozen python -u "$run/run_r2.py" "$name" \
    --label "replay_${name}" --refinement 2 --seed "$output/attempts/replay_mesh2.json" \
    --wall-limit-s 175 > "$output/attempts/replay_${name}.log" 2>&1
done
MPLBACKEND=Agg timeout 25s uv run --frozen python "$run/compare.py" --thermal-probe --replay
```

The shorter mesh is used for sensitivity. The retained cold and warm cases were seeded directly from the 18-node baseline. This run record awaits independent review.
