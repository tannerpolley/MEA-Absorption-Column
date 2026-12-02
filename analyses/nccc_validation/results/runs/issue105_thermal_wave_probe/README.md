# Issue #105 · Case 7C thermal-wave probe (multiplicity and Aronu/Jou CO₂ equilibrium)

This directory retains the 33-node reduced-film Case 7C probes testing whether (1) a cool lower-bulge seed below the ~64–65 °C latent-heat thermal-wave crossover reaches a second cool-upper-bed branch under Fit A, and (2) replacing the CO₂ equilibrium driving force within the measured 30 wt% domain with Aronu et al. (2011) vs Jou et al. (1995) shifts the thermal wave downward.

- **Engine:** pinned `epcsaft 0.1.2` (`10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe8284...`); accepted liquid solves recorded MA57 (`HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/`).
- **Basis:** 33-node trapezoidal reduced-film Case 7C from `analyses/nccc_validation/results/runs/issue105_energy/`, holding water closure, calorics, and transport fixed and modifying only the CO₂ gas-film equilibrium driving force (`check_probe.py` verified exact Fit A replay, opposite Aronu/Jou driving-force signs on the hot profile, and residual isolation to the CO₂ gas-film equation).
- **Provenance:** interpolated 30 wt% MEA VLE inputs and SHA-256 receipts are in [inputs/vle_provenance.json](inputs/vle_provenance.json).

## Retained outcomes

Every computed attempt is retained under [attempts/](attempts/) and summarized in [summary.csv](summary.csv) and [summary.json](summary.json).

| Attempt | Status | Scaled residual | Capture (%) | Peak liquid T (°C) | Peak location (m) |
|---|---|---:|---:|---:|---:|
| `fit_a_hot` | Accepted (`Solve_Succeeded`) | `5.13e-11` | `70.46` | `76.62` | `5.12` |
| `jou_hot_restart` | Accepted (`Solve_Succeeded`) | `5.43e-09` | `71.16` | `76.77` | `5.12` |
| `aronu_hot` | Undecided (`User_Requested_Stop`) | `0.509` | `67.46` | `75.08` | `4.90` |
| `aronu_hot_linear` | Undecided (`User_Requested_Stop`) | `0.319` | `69.54` | `76.32` | `5.12` |
| `fit_a_cool` | Undecided (`User_Requested_Stop`) | `10.79` | `78.02` | `93.62` | `4.90` |
| `aronu_cool` | Undecided (`User_Requested_Stop`) | `9.70` | `80.75` | `93.13` | `2.13` |
| `jou_cool` | Undecided (process timeout) | `210.6` | `87.03` | `77.42` | `2.13` |

## Interpretation and open limits

1. **Accepted controls:** `fit_a_hot` reproduced the retained hot upper-bed solution (`53.75, 69.42, 73.01, 75.03, 76.33 °C` at `0.0–4.8 m` vs Morgan Table C2 `54.90, 51.40, 54.70, 58.20, 51.20 °C`). The Jou control (`jou_hot_restart`) also converged cleanly to a nearly identical hot upper bed (`+0.69 pp` capture, taps within `0.16 K`, hottest tap still at `4.8 m`). Both accepted solutions close terminal CO₂ and water within `1e-8 mol/s` and enthalpy within `0.001 kW`.
2. **Undecided arms:** Aronu reversed the CO₂ driving force on the hot profile (`4.67–5.12 m` in log-pressure interpolation; `2.41–5.32 m` in linear-pressure interpolation), and the hot restart lowered the residual to `0.319–0.509` (and `0.016` on the final callback iterate retained under `attempts/aronu_hot_full/`), but did not converge within the bounded wall limit. All cool-seed starts stalled at wall/iteration limits with material equation defects (`1.44–1.61 mol/(m² s)` CO₂ film or `102 kW` gas energy).
3. **Conclusion:** Jou confirms that a Fit-A-like hot-solvent CO₂ equilibrium keeps the hot upper bed intact. Both **Fit A branch multiplicity** and **whether converged Aronu shifts the thermal wave downward** remain **undecided** pending homotopy/continuation from Fit A to Aronu (or a converged PAS 7C solve) and testing interfacial liquid-side thermal resistance.

## Replay

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python analyses/nccc_validation/results/runs/issue105_thermal_wave_probe/report.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python analyses/nccc_validation/results/runs/issue105_thermal_wave_probe/check_probe.py
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```
