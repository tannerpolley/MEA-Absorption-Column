# Wider NCCC validation on Fit A

This comparison covers **16 modeled operating points across 15 plant cases**. It adds the 12 m uncooled cases 1D–4D and the 18 m intercooled case K4 to the retained 6 m 1C–7C and 18 m K6, K6-corrected, K9 and 3A results. The study compares the species-resolved film with the reduced finite-rate film. K6-corrected is a lean-loading sensitivity at 0.365 mol CO₂/mol MEA for the same K6 plant data. Regime means use K6 once at its reported 0.347. The study follows the [approved Core design](https://github.com/tannerpolley/MEA-Absorption-Column/issues/117#issuecomment-7424860898).

## Results

The [capture and loading table](capture_and_loading_summary.csv) records both closures and their status for all 16 operating points. The [species-film summary](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/summary.csv) gives one row per point, and the [regime table](regime_summary.csv) provides unweighted mean capture and rich-loading errors for distinct cases with both accepted predictions and RMSE over the available packing taps. Signed errors are prediction minus observation.

Among the 12 m uncooled cases, the species-film capture mean absolute error is 5.67 percentage points, with a +4.26 percentage point mean error. The reduced-film values are 5.01 and +3.11 percentage points. Species-film capture error ranges from −2.83 points in 3D to +11.79 points in 2D. The species film overpredicts rich loading in 1D–3D by 0.021–0.090 mol CO₂/mol MEA and underpredicts it in 4D by 0.014 mol/mol. Rich-loading overprediction is therefore already present among the uncooled 12 m cases. These case sets span different inlet conditions, so the regime comparison describes their observed settings.

Across the 32 two-bed taps, liquid and vapor RMSE are 4.83 and 5.34 K for the species film and 4.15 and 4.76 K for the reduced film. The species-film curves are warmer than 28 of the 32 taps in each phase, with mean liquid and vapor differences of +3.32 and +2.57 K. The corresponding one-bed mean differences are +5.31 and +3.57 K. The large 2D capture error accompanies tap RMSE below 4.66 K for both phases. Among the one-bed cases, 7C has −2.74 percentage points of capture error and liquid and vapor tap RMSE of 18.56 and 19.12 K.

For the retained intercooled cases, increasing the K6 lean loading to 0.365 reduced the species-film capture excess from +19.31 to +12.30 percentage points. The predicted rich loading increased from 0.522 to 0.525 mol/mol against a measured 0.469. The species-film minimum bulk driving force is 0.87 kPa in the upper K6 bed and 0.43 kPa at the K9 bottom boundary. In 3A, the species-film curves are warmer than 11 of the 12 taps in each phase, with liquid and vapor RMSE of 6.04 and 5.91 K under the assumed cooling conditions.

On the fine K4 grid, the reduced film predicts 82.58% capture and 0.545 mol/mol rich loading. Capture exceeds the gas- and liquid-side estimates by 4.48 and 11.72 percentage points, respectively. Predicted liquid and vapor peaks are 71.50 and 70.98 °C. The upper and lower cooler duties are 14.85 and 4.08 kW. The bulk CO₂ driving force reaches its minimum of 1.55 kPa at the bottom boundary.

**K4 species film remains unresolved.** Its 17-node-per-bed attempt returned a rejected state. Both 33-node-per-bed species attempts reached their 1,800 s worker limits during global collocation before returning a candidate or a final residual. The paired intercooled regime statistics use K6, K9 and 3A. The K4 values in the parity plots and driving-force panel come from the accepted 33-node reduced film.

The temperature comparison uses 79 observed packing taps. The [tap snapshot](temperature_taps.csv) contains a row for each tap and closure, with both liquid and vapor predictions. The [axial profiles](axial_profiles.csv) retain temperatures, apparent liquid loading, interfacial CO₂ flux and gas-minus-bulk-liquid CO₂ fugacity at native nodes. The cooler-side endpoints share an axial coordinate but have distinct bed labels and liquid states.

<!-- BEGIN NUMERICAL TABLES -->

### Case and regime metrics

| Case | Measured capture (%) | Reduced capture (%) | Species capture (%) | Species capture error (pp) | Species rich-loading error (mol/mol) | Species liquid / vapor tap RMSE (K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1C | 97.10 | 98.36 | 97.77 | +0.67 | -0.046 | 4.54 / 6.56 |
| 2C | 92.30 | 94.75 | 93.84 | +1.54 | -0.022 | 4.48 / 6.37 |
| 3C | 89.50 | 86.83 | 88.49 | -1.01 | -0.070 | 4.70 / 7.03 |
| 4C | 88.90 | 87.48 | 89.58 | +0.68 | -0.010 | 8.36 / 10.33 |
| 5C | 86.40 | 90.75 | 90.65 | +4.25 | -0.023 | 8.66 / 10.11 |
| 6C | 60.20 | 69.08 | 72.67 | +12.47 | +0.053 | 6.36 / 7.04 |
| 7C | 76.40 | 70.48 | 73.66 | -2.74 | +0.007 | 18.56 / 19.12 |
| 1D | 78.40 | 84.32 | 85.96 | +7.56 | +0.090 | 6.51 / 6.89 |
| 2D | 80.50 | 90.09 | 92.29 | +11.79 | +0.044 | 4.65 / 4.64 |
| 3D | 87.00 | 83.20 | 84.17 | -2.83 | +0.021 | 3.31 / 4.69 |
| 4D | 96.40 | 97.13 | 96.89 | +0.49 | -0.014 | 4.28 / 4.80 |
| K4 | 78.10 | 82.58 | No accepted result | — | — | — |
| K6 | 59.03 | 77.01 | 78.34 | +19.31 | +0.053 | — |
| K6-corrected | 59.03 | 70.14 | 71.32 | +12.29 | +0.056 | — |
| K9 | 55.48 | 64.66 | 64.75 | +9.27 | +0.067 | — |
| 3A | 81.10 | 93.21 | 93.69 | +12.59 | +0.077 | 6.04 / 5.91 |

| Regime | Plant cases with both results | Capture MAE, reduced / species (pp) | Capture bias, reduced / species (pp) | Tap RMSE, reduced liquid / vapor (K) | Tap RMSE, species liquid / vapor (K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-bed uncooled | 7 | 3.85 / 3.34 | +0.99 / +2.27 | 8.57 / 9.82 | 9.20 / 10.40 |
| 2-bed uncooled | 4 | 5.01 / 5.67 | +3.11 / +4.26 | 4.15 / 4.76 | 4.83 / 5.34 |
| 3-bed intercooled | 3 | 13.09 / 13.72 | +13.09 / +13.72 | 5.89 / 5.78 | 6.04 / 5.91 |

<!-- END NUMERICAL TABLES -->

## Experimental basis

- **2017 cases.** Morgan et al. (2020), Table A1 (pp. 18–19), supplies inlet flow, pressure, composition, loading and capture. The reported gas mass flow is interpreted as total wet mass, the listed CO₂ and O₂ mole fractions as dry, and the inlet is saturated at the measured gas temperature and inlet pressure. The source leaves the gas mass-flow moisture basis unspecified. Lean inlet temperature is set to 45.0 °C for 1C–3C and 3D. The remaining inlet temperatures use the reported values. [Morgan et al. (2020)](https://doi.org/10.1016/j.apenergy.2020.114533)
- **2014 intercooled cases.** Akula et al. (2021) SI Tables S17–S18 (pp. 19–20) supply loaded lean solvent and wet gas flow, gas composition, temperatures, pressure and intercooler settings. The S17 wet gas mass fractions are normalized and converted with Engine molar masses. IC1 is upper and IC2 is lower. Each draw fraction is the reported cooler mass flow divided by reported rich solvent mass flow, capped at one. For K4, IC1 draws 1.00000 and returns at 43.34 °C. IC2 draws 0.72676 and returns at 43.33 °C. K4's inlet loading is 0.083 and measured rich loading is 0.470 mol CO₂/mol MEA. The capture comparison uses Morgan et al. (2018) gas-side values and preserves the liquid-side closure estimates. For K4 they are 78.10% and 70.86%, respectively. [Akula et al. (2021)](https://doi.org/10.1021/acs.iecr.0c05035), [Morgan et al. (2018)](https://doi.org/10.1021/acs.iecr.8b01472)
- **Packing temperatures.** Morgan (2020) Tables C2, C3 and C1 give 35 one-bed, 32 two-bed and 12 3A taps, respectively. Height is measured from the packing bottom, with $z = H(1-r)$ for the source's depth fraction $r$. Both simulated phases are interpolated to each tap. Sensor phase and per-tap measurement uncertainties are unspecified. The Akula cases have no tabulated packing taps. The 3A model assumes a full draw and a 40.0 °C return at each intercooler.

[Case inventory](case_inventory_and_inputs.csv) records the feed and cooler conventions, declared inlet quantities, observation uncertainties and source hashes. The [new sole-source transcriptions](inputs) preserve Morgan's Table A1 rows and all Table C3 taps for 1D–4D, plus Akula S17–S18 column 3 for K4. The A1 rows agree cell-for-cell with the runtime's retained 2017 CSV on the 22 tabulated values per case. [Provenance](provenance.json) records the source PDF digests, curated tables, run inputs and exact retained attempt identities.

## Numerical basis and checks

Both closures use the twelve-state conserved column, reactive solved-state hydraulic density, and Fit A thermodynamics (MEA_A_196faf11). The 0.64 m column has 6 m of MellapakPlus252Y per bed. The reduced closure uses the physical free-CO₂ Henry basis with nine quadrature points. The species film uses 96 cells, a frozen Dugas multiplier of 0.5902, and zero mobility power. The reported operating points use trapezoidal collocation with end clustering 1, a scaled tolerance of 10⁻⁷ and an iteration limit of 60. Each new species solve starts from the reduced-film solution at the same grid.

The new calculations use pinned Engine 0.1.2 at commit 38fba6d496b64f932c3235359f86fc4ffa7393cf, wheel SHA-256 9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1, and the Fit A thermodynamics packet with SHA-256 d02950d208055e03df4f02f2296a3155e86121673287441284a6078b5c243ce3. The 65-node one-bed comparisons reuse the seven-case archive and its original Engine 10b6a052. The independent Engine adoption check compares the previous and current wheel at 33 nodes in 1C–5C and 65 nodes in 6C–7C. Bulk fugacity is evaluated on retained one-bed states with the pinned wheel. The retained intercooled axial fugacity comes from the #114 Fit A snapshot. The column linear solve uses CasADi/IPOPT MUMPS. MA57 is recorded for the accepted new species-film solves. The eight accepted new reduced-film solves lack a phase-solver record. Their MA57 entries in the attempt ledger come from separate evaluations of their retained bulk states. [Engine adoption parity evidence](../../../../solver_cost/results/runs/issue21_38fba6d4_7case/parity.csv)

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

[Refinement and certificates](refinement_and_certificates.csv) gives the solver statuses, energy, material and film defects, plus axial spot checks. Thresholds are 10⁻⁷ for scaled column and physical residuals, 0.01 W for global energy, 10⁻⁵ K for cooler blending, and 10⁻⁶ for the scaled film charge, current, element-flux and omitted-balance defects. The reduced mesh spot checks compare 65→129 nodes in 2D and 17→33 nodes per bed in K4. The 2D temperature check uses both phases at each measured tap. As K4 has no taps, its temperature check pairs the shared nodes of each bed, preserving both sides of the coolers. The escalation limits are 0.01 percentage points in capture and 0.1 K in temperature.

Across the accepted new column calculations, the maximum scaled column and physical residuals are both 8.92 × 10⁻⁸. The maximum absolute global energy defect is 4.94 × 10⁻⁵ W, the maximum cooler blend discrepancy is 5.68 × 10⁻¹⁴ K, and the largest of the four scaled species-film conservation defects is 6.55 × 10⁻⁸. The maximum CO₂ and water balance drifts are 3.36 × 10⁻¹⁰ and 5.04 × 10⁻⁸ mol/s, respectively.

The 2D reduced check changed capture by +0.00062 percentage points and either phase's tap temperature by at most 0.0034 K. The reported 2D basis is 65 nodes. The K4 reduced check changed capture by −0.00167 percentage points. It changed liquid and vapor temperatures by as much as 2.330 K and 0.416 K, both at 17.77 m, about 0.23 m below the lean feed. K4 uses the finer grid for the thermal comparison.

[Attempt ledger](attempts.csv) records each feed bracket check and column attempt, including refusals, retained requests, original JSON and logs. [Interrupted attempts](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/previous_attempts) retain the input, checkpoint and stderr. IPOPT CPU and wall times refer to its solver statistics and the attempt wall time includes preparation and certification. Timings are individual observed runs on the shared host. The costly step is Jacobian evaluation through reactive phase and film actions. Reusing the one-bed and intercooled archives and refining only the designated spot checks reduces solve count without dropping validation cases.

For 1D and 3D, the conductance margin was nonpositive at the initial upper bounds. The successful 0.7 endpoint had a positive conductance margin and a flux-residual sign opposite to zero loading. K4 had a positive conductance margin and still-negative flux residual at 1.5. The widened upper bound of 2.0 yielded a positive endpoint residual of 0.04756 mol m⁻² s⁻¹ against −0.06536 mol m⁻² s⁻¹ at zero. These changes affect the feed initialization only.

The 4D direct 65-node solve was stopped at 700 s following trials with nonpositive finite-rate film conductance and acceptance of its matched 17-node upwind start at a scaled residual of 6.51 × 10⁻⁸. The upwind solution seeded the 65-node trapezoidal result. In K4, both feed starts encountered rejected phase-action trials. The alternate 9-node trial evaluated a CO₂/MEA ratio above 900 mol/mol, far outside the operating range. The direct 17-node-per-bed start recovered and passed at a scaled residual of 1.64 × 10⁻⁹. The alternate attempt was stopped at 265 s once the 17-node solution was available. The two interrupted records retain the rejected trial conditions.

The [initial-state probe](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/previous_attempts/species_seed_probe.json) found that the reduced profiles transferred their closed balances to the slow species-film starts, while the initial detailed film equations retained much larger defects. In 4D the largest scaled initial film residual was 439 at the lean inlet. The final solve passed after 43 iterations with a residual of 1.41 × 10⁻⁸. Jacobian evaluations consumed 958 of 1,108 s of measured IPOPT CPU time. At the K4 lean inlet, the seed had a scaled CO₂ continuity defect of about 7.95 × 10⁵ on both grids. The 17-node species attempt reached 60 iterations with a scaled residual of 4.83 × 10³. It still had an interfacial heat residual of 24.6 kW/m² at the bottom and a film charge defect of 0.181 against a 10⁻⁶ limit. Its full trial profile is retained in the attempt ledger.

At the K4 lean inlet, the 33-node seed gave 0.00651 mol m⁻² s⁻¹ of gas-side CO₂ flux and 0.02214 mol m⁻² s⁻¹ in the species film. Holding the bulk state fixed in a [one-node diagnostic](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/previous_attempts/k4_top_fixed_bulk_probe.json) brought both fluxes to 0.001898 mol m⁻² s⁻¹ in nine Newton steps and reduced the maximum scaled residual to 3.30 × 10⁻⁷. This localized the large seed discrepancy to the detailed algebraic interface equations and motivated a bounded alternate initialization of the fine-grid solve.

The direct 33-node species attempt reached the 1,800 s wall limit during global collocation before returning a candidate. The [alternate initializer](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/k4_seed_retry.py) applied the fixed-bulk step at 13 nodes from 16.15 to 18.00 m where the initial scaled CO₂ continuity defect exceeded 10³. Each correction reduced the local residual to at most 3.30 × 10⁻⁷. The full attempt uses the 33-node-per-bed equations and original column certificates. [Projection record](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/attempts/K4/species_33_projected/local_projection.json)

## Figures

| Figure | Comparison |
| --- | --- |
| [Capture and rich-loading parity](fig1_nccc_parity_by_regime.pdf) | Capture bars are one measured SD in 2017 and the measured gas-to-liquid closure span in 2014. Filled markers identify the species-resolved film. Both panels label K4 as reduced only. |
| [Two-bed temperature profiles](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/fig2_two_bed_temperature_profiles.pdf) | Curves and 32 measured temperatures in 1D–4D. The 6 m line is the internal bed boundary. Labels give species-film capture and liquid/vapor tap RMSE. The dagger marks the imputed 3D lean temperature. |
| [One-bed temperature gallery](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/fig3_one_bed_temperature_gallery.pdf) | Both closures against all 35 one-bed observations. Daggers identify the imputed lean temperatures in 1C–3C. |
| [Intercooled comparison](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/fig4_intercooled_profiles_and_driving_force.pdf) | Capture and rich-loading errors, bulk CO₂ driving force split at the cooler elevations, and 3A's two phase temperature curves against its 12 taps. |

## Replay

The retained CSVs are enough to render the current study figures.

```bash
uv run --frozen python analyses/nccc_validation/scripts/issue117_wider_nccc/plot.py --render-only
```

Full solver and summary replay uses the
[archive checkout](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc).

From the repository root, set the four numerical library thread counts to one and make the existing HSL library available via `EPCSAFT_HSL_LIBRARY`. After repository setup, use the study's [runner](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/run.py) through `uv run --frozen python` on a fresh copy of this study directory without its attempt records. The runner verifies the endpoint bracket before solving and refuses to overwrite an attempt directory. For 2D the runner attempts the 65-node species solve before the 129-node reduced refinement. For K4 it runs the 33-node-per-bed reduced refinement before attempting the 17-node-per-bed species solve. For the 4D recovery, prepare the accepted upwind seed with `--coarse-start 4D`, then use `--retry-from-coarse 4D` after the interrupted or unsuccessful direct attempt has been written. Use `--refine 2D` and `--refine K4` after the reduced spot checks to apply the recorded escalation criterion. Run [summarize.py](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue117_wider_nccc/summarize.py) to rebuild the tables and [plot.py](../../../scripts/issue117_wider_nccc/plot.py) with `--render-only` to render from the CSV snapshots. The latter supports an output directory for checking the plots independently of the delivered files.

Use `--allow-unresolved-k4` with the summarizer to reproduce the status-only K4 species row from the retained attempts. The stored attempt JSON files use lossless gzip. Replays that reuse a stored attempt as a warm start can decompress it to the request's declared `attempt.json` path.
