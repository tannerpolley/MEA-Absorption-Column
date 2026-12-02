# Nine-species and twelve-state absorbers on one gas feed and one bulk vapor parameter set

[Issue #107](https://github.com/tannerpolley/MEA-Absorption-Column/issues/107) asks how much of the capture difference between the two absorber models on NCCC 2017 Cases 1C–7C comes from their different inlet conventions and vapor PC-SAFT inputs.

**Result.** With identical feeds and vapor parameters, the twelve-state species film has a capture mean absolute error (MAE) of 3.34 percentage points (pp) and the nine-species column 6.26 pp. The species film predicts lower capture in all seven cases, by 0.97 to 7.64 pp (mean 3.99 pp). Inlet conventions and vapor parameters do not explain that difference. Matching them raises the mean absolute difference from 3.48 to 3.99 pp. Replacing the nine-species bulk vapor parameters changes capture by at most 0.0011 pp.

These are comparisons of model predictions with pilot-plant data. They do not establish which transfer calculation is correct.

## Gas-flow basis

Neither source inspected here settles whether the reported inlet gas mass flow includes water.

- Morgan et al. (2020), *Applied Energy* 262, 114533, Table A1 gives "Inlet Flue Gas Flowrate (kg/h)" without a basis. Footnote b puts the gas *composition* on a dry basis throughout the paper and recommends water saturation at the inlet temperature and pressure. It says nothing about the mass flow.
- The [NCCC final report for 2008–2014](https://www.osti.gov/servlets/purl/1234431), section 2.2.1, says a V-cone differential-pressure meter measures the gas entering the absorber. Such a meter sees the whole moist stream, but the report does not say whether the recorded flow was then converted to dry gas.
- The issue names the absorber-inlet flow tag FI-1001. That tag appears in neither document, and a search did not find an NCCC report of the 2017 campaign that defines it. The basis of FI-1001 therefore remains unverified.

The comparison assumes total wet mass for both models and uses dry mass as the sensitivity.

## Matched inputs

The matched wet basis uses the reported mass as total wet gas, water saturation from the repository vapor-pressure correlation at the inlet temperature and pressure, the measured gas-inlet pressure, and `MEA_neutral_vapor/parameters.json` (SHA-256 `a5ff7a3a…`) for the bulk vapor. The dry sensitivity scales all four gas species so that CO₂ + N₂ + O₂ carries the reported mass, about 5 % more gas.

`parity.csv` compares the resolved inputs of the two models. All ten quantities (four gas and three liquid molar feeds, two inlet temperatures, inlet pressure) are exactly equal, and the vapor file hash is the same, in all 7 wet and all 7 dry pairs. The nine-species inlet flows in the solved profiles match these feeds within 3 × 10⁻¹¹ mol/s.

| Nine-species stage | Gas mass read as | Inlet humidity | Pressure | Bulk vapor file |
|---|---|---|---|---|
| `original` | dry | PC-SAFT | reported top | `pc-saft.json` |
| `inlet_pressure` | dry | PC-SAFT | measured inlet | `pc-saft.json` |
| `dry_old` | dry | correlation | measured inlet | `pc-saft.json` |
| `wet_old` | wet | correlation | measured inlet | `pc-saft.json` |
| `wet_new` | wet | correlation | measured inlet | `parameters.json` |
| `dry_new` | dry | correlation | measured inlet | `parameters.json` |

`pc-saft.json` has a CO₂ dispersion energy of 169.21 K and no CO₂–water correction. `parameters.json` has 173.44 K and 0.01326.

## Captures

| Case | Measured % | Nine species, original | Nine species, matched wet | Species film, matched wet | Nine species, matched dry | Species film, matched dry |
|---|---:|---:|---:|---:|---:|---:|
| 1C | 97.1 | 98.73 | 98.75 | 97.77 | 98.73 | 97.63 |
| 2C | 92.3 | 96.92 | 96.94 | 93.84 | 96.90 | 93.28 |
| 3C | 89.5 | 92.79 | 92.98 | 88.49 | 92.74 | 87.68 |
| 4C | 88.9 | 93.00 | 93.16 | 89.57 | 92.90 | 88.96 |
| 5C | 86.4 | 93.47 | 93.56 | 90.65 | 93.45 | 90.33 |
| 6C | 60.2 | 79.22 | 80.31 | 72.67 | 79.11 | 71.06 |
| 7C | 76.4 | 76.89 | 78.91 | 73.66 | 76.89 | 72.20 |

## Accuracy over seven cases and 35 temperature taps

| Calculation | Capture MAE, pp | Liquid tap RMSE, K | Vapor tap RMSE, K |
|---|---:|---:|---:|
| Nine species, original inputs | 5.74 | 9.18 | 10.45 |
| … with measured inlet pressure | 5.69 | 9.36 | 10.63 |
| … with correlation humidity | 5.70 | 9.36 | 10.62 |
| … with mass read as wet | 6.26 | 9.74 | 11.01 |
| **Nine species, matched wet** | 6.26 | 9.75 | 11.01 |
| **Species film, matched wet** | 3.34 | 9.20 | 10.40 |
| Reduced film, matched wet | 3.85 | 8.57 | 9.82 |
| Nine species, matched dry | 5.70 | 9.36 | 10.62 |
| Species film, matched dry | 3.20 | 8.75 | 9.95 |
| Reduced film, matched dry | 4.05 | 8.15 | 9.41 |

The taps report one temperature, compared here with the liquid and the vapor predictions separately.

## Effect of each change

| Change | Mean signed capture change, pp | Mean absolute, pp | Largest absolute, pp | Liquid tap RMS change, K | Vapor tap RMS change, K |
|---|---:|---:|---:|---:|---:|
| Reported top → measured inlet pressure | -0.055 | 0.058 | 0.168 | 0.424 | 0.389 |
| PC-SAFT → correlation humidity | 0.014 | 0.016 | 0.061 | 0.061 | 0.014 |
| Mass read as dry → wet | 0.555 | 0.555 | 2.020 | 0.648 | 0.590 |
| `pc-saft.json` → `parameters.json`, wet | -0.0002 | 0.0003 | 0.001 | 0.0006 | 0.0002 |
| **Nine species → species film, matched wet** | -3.991 | 3.991 | 7.642 | 1.651 | 1.501 |
| Original nine species → species film (wet) | -3.479 | 3.479 | 6.551 | 1.028 | 0.947 |
| `pc-saft.json` → `parameters.json`, dry | -0.0001 | 0.0002 | 0.0005 | 0.0007 | 0.0002 |
| Nine species → species film, matched dry | -4.226 | 4.226 | 8.051 | 1.763 | 1.641 |
| Species film, dry → wet | 0.789 | 0.789 | 1.608 | 0.788 | 0.754 |
| Reduced → species film, wet | 1.274 | 1.733 | 3.590 | 0.981 | 0.970 |

The first four rows take the nine-species column from its original inputs to the matched wet basis. The fifth replaces the column model at fixed inputs. Reading the mass as wet instead of dry raises nine-species capture by up to 2.02 pp (7C) and species-film capture by up to 1.61 pp (6C). This unresolved measurement question is the largest input effect. Either reading leaves the species film with the lower capture MAE. Temperatures barely separate the models: the matched wet liquid RMSE values are 9.75 K and 9.20 K, and both are dominated by Case 7C at about 18 K.

## Differences that remain after matching

1. **CO₂ transfer.** The nine-species column multiplies the liquid coefficient by the explicit Gaspar–Fosbøl enhancement factor. The species film solves reaction and diffusion across 96 film cells with the 0.5902 rate multiplier from the Dugas slope fit. This is the main difference in formulation. Within the twelve-state model alone, replacing the reduced film by the species film changes wet capture by −0.91 to +3.59 pp.
2. **Pressure.** The nine-species column holds the inlet pressure over its height (`dP_dz = 0`). The matched wet species-film columns lose 314 to 1727 Pa. Moving the nine-species pressure from the reported top value to the inlet value changes capture by at most 0.17 pp.
3. **CO₂ vapor fugacity.** The bulk vapor file sets density, enthalpy and water fugacity in the nine-species column. Its CO₂ fugacity still comes from the fit-A liquid file (169.21 K) evaluated on a CO₂–MEA–water vapor without N₂ and O₂. The retained `fitA_epcsaft_properties_20261128` profiles give a fugacity coefficient of 0.9962–0.9987 on that basis and 0.9967–1.0000 with all four gases, a difference of at most about 0.2 %.
4. **Energy, water and interface equations.** The two columns use different interface balances and water-transfer expressions. Their separate effects were not isolated here.

## Numerical evidence

All 42 nine-species solves and all 28 twelve-state results (14 species film, 14 reduced film) were accepted. Twelve-state scaled residuals are at most 5 × 10⁻⁸ and terminal CO₂ and water balances close to rounding in both models. The nine-species solves use the SciPy tolerance 0.01. Re-solving the seven matched wet cases at 10⁻⁴ changes capture by at most 0.0017 pp and tap temperatures by at most 0.005 K (`nine_refinement.csv`). The species film uses 33 axial nodes for 1C–5C and 65 for 6C–7C, where the mesh change is at most 0.022 pp under the standing decision in `AGENTS.md`. The seven wet species-film results and their reduced profiles are reused from `analyses/species_film/results/runs/`; `summarize.py` checks every input hash and the Engine wheel hash before using them.

### Earlier attempts that timed out

`starved_attempts/` lists 19 solves that stopped at their wall limit and keeps the non-empty logs. Two causes were found.

- **CPU and memory limits shared with other jobs.** The agent control group allows 8 cores and 8 GB. Its counters showed heavy throttling. In those logs single function batches of the Henry starting solve, which normally take about 0.1 s, took 5–45 s. The unchanged `nine/1C/original` request, stopped at 240 s before, then converged in 38 s from the same cold start.
- **A poor starting profile.** `7C/wet_old` also diverged: its cold Henry starting solve grew from 65 to 592 nodes with residuals of 5.6, 4.6 and 27. Starting from the accepted `dry_old` profile converges in one iteration and 27 s.

`run_study.py` now starts each nine-species stage from the previous accepted one (12–50 s per solve). The column runner accepts a twelve-state starting profile only for the identical feed, so wet profiles cannot start a dry solve. Each dry case therefore starts on 17 nodes and is refined, as in #109. Cases 3C and 7C keep dry reduced-film results from a direct start on the final mesh. Some 3C and 7C nine-species stages also keep cold starts, and the starting profile is named in each attempt that records it.

## Files and reproduction

`attempts.csv` lists every result with its source hash, residuals and run time. `captures.csv`, `taps.csv`, `capture_deltas.csv` and `tap_deltas.csv` hold the case values; `metrics.csv` and `delta_metrics.csv` hold the summaries above. `nine/` and `dry/` hold the requests, logs and solved profiles. Accepted results are reused, so give `--output` a new directory to recompute them.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=analyses/nccc_validation/results/runs/issue107_common_basis
uv run --frozen python $R/run_study.py nine
uv run --frozen python $R/run_study.py dry-twelve
uv run --frozen python $R/summarize.py --require-complete
uv run --frozen python $R/refine_nine.py
```

Engine 0.1.2, commit `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`. Phase calculations use MA57 from HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
