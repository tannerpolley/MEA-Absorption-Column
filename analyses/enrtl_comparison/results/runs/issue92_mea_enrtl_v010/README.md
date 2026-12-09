# Liquid equilibrium and NCCC absorber performance

Across NCCC 2017 Cases 1C–7C, replacing nine-species Fit-A ePC-SAFT with the six-species Zhang eNRTL liquid lowered capture in every case. Mean absolute capture error fell from 5.66 to 3.98 percentage points (pp). The local six-parameter eNRTL fit gave 4.05 pp. In 6C, Fit A overpredicted capture by 18.74 pp and Zhang by 5.85 pp. In 7C, Fit A was within 0.40 pp and both eNRTL models underpredicted by more than 11 pp. The 7C discrepancy remains open in [issue #105](https://github.com/tannerpolley/MEA-Absorption-Column/issues/105).

## Capture and temperature

Each case supplies one capture and five Morgan Table C2 thermocouple readings. Each reading is compared separately with liquid and vapor temperature at the same height. The column coordinate increases from bottom to top, opposite the table coordinate. Signed errors are model minus observation.

| Cases | Liquid | Capture MAE (pp) | Bias (pp) | Liquid RMSE (K) | Vapor RMSE (K) |
|---|---|---:|---:|---:|---:|
| 1C–7C, 35 taps | Fit A | 5.66 | +5.54 | 9.33 | 10.61 |
| | Zhang 2011 | 3.98 | −1.99 | 8.26 | 9.59 |
| | Local six-parameter | 4.05 | −3.19 | 8.03 | 9.38 |
| 1C–6C, 30 taps | Fit A | 6.53 | +6.53 | 6.81 | 8.53 |
| | Zhang 2011 | 2.69 | −0.36 | 5.57 | 7.43 |
| | Local six-parameter | 2.42 | −1.41 | 5.32 | 7.23 |

| Case | Observed capture (%) | Fit A (%) | Zhang (%) | Local (%) |
|---|---:|---:|---:|---:|
| 1C | 97.1 | 98.73 | 97.31 | 97.31 |
| 2C | 92.3 | 96.92 | 91.73 | 91.02 |
| 3C | 89.5 | 92.72 | 84.24 | 83.24 |
| 4C | 88.9 | 92.90 | 85.59 | 84.93 |
| 5C | 86.4 | 93.38 | 87.32 | 86.60 |
| 6C | 60.2 | 78.94 | 66.05 | 62.81 |
| 7C | 76.4 | 76.00 | 64.63 | 62.55 |

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/capture_errors.png)

The archived native-Jacobian Fit-A correlation-property runs at 43.99 kJ/mol gave 5.74 pp MAE and liquid/vapor RMSE of 9.38/10.66 K. The archived all-Engine property runs gave 5.86 pp and 9.24/10.51 K. Both used the reduced CO₂/MEA/H₂O vapor fugacity, temperature states and the former enhancement-factor concentration divisor. With the archived correlation inputs, the current base branch gives 92.70% in 3C. Restoring the divisor (1.04542981654115) in the enhancement equation and its derivative reproduces 92.83%. [Retained #95 values](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/retained_95_summary.json) · [Paired native 3C replay](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/legacy_replay.json)

## Contribution of each liquid property

The fugacity-only solve replaces liquid CO₂ fugacity and keeps Fit-A speciation and true molar density. The speciation-only solve keeps Fit-A CO₂ fugacity and replaces the true species fractions and the conversion to concentrations. This also changes the water fraction used in the common saturation expression. Every solve recalculates the bulk Henry coefficient as liquid CO₂ fugacity divided by free molecular CO₂ concentration. The interaction is the full change less the two single-swap changes. Mixed states serve as sensitivity calculations.

| Mean capture change over seven cases (pp) | Fugacity only | Speciation and concentration | Interaction | Full change |
|---|---:|---:|---:|---:|
| Zhang minus Fit A | −2.61 | −3.94 | −0.99 | −7.53 |
| Local minus Fit A | −3.15 | −4.63 | −0.96 | −8.73 |

At the same 707 Fit-A liquid profile states, the median eNRTL/Fit-A free molecular CO₂ concentration ratio is 0.49 for Zhang and 0.40 for the local fit. The median fugacity ratios are 1.21 and 1.14. The median ratios of the transfer Henry coefficient are 2.53 and 2.87, raising the liquid-side resistance on a fugacity basis. [Case decomposition](attribution.csv) · [Fixed-state properties](fixed_state.csv.gz)

## Matched inputs, balances and mesh

All 52 solves used the same enhancement factor, density/enthalpy/heat-capacity and water saturation correlations, with 43.99 kJ/mol for water vaporization. CO₂ vapor fugacity used the four-component wet PC-SAFT gas from `MEA_neutral_vapor/pc-saft.json` independently of the liquid. The 2017 gas flow was interpreted as dry mass, the reported gas composition as dry, and the gas saturated at inlet temperature and pressure. The gas mass-flow basis is ambiguous in the pilot source. Cases 1C–3C use the imputed 318.15 K lean inlet. Every model received exactly the same resolved gas and liquid molar feeds for its case. [Feed flows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/resolved_feeds_mol_s.csv) · [Source basis investigation](https://github.com/tannerpolley/MEA-Absorption-Column/issues/107)

The seven states include the two phase enthalpy flows, making net enthalpy flow a linear invariant alongside CO₂ and H₂O. The SciPy BVP used numerical Jacobians, 21 initial nodes, RMS tolerance 0.05, boundary tolerance 0.001 and up to 1,000 adaptive nodes. Each model started from the same retained case profile converted to enthalpy flows. Every run converged within its 300 s wall limit, with zero guard penalties. Every eNRTL evaluation remained in the released evaluator’s validation domain.

| 3C model | Final nodes from initial 21 → 41 | Capture change (pp) | Largest liquid tap change (K) | Largest vapor tap change (K) |
|---|---:|---:|---:|---:|
| Fit A | 23 → 41 | +0.0053 | 0.0099 | 0.0038 |
| Zhang | 24 → 42 | +0.0051 | 0.0045 | 0.0017 |
| Local | 24 → 42 | +0.0044 | 0.0036 | 0.0014 |

Across 101 reported axial stations in all 52 runs, the largest peak-to-peak range of vapor minus liquid flow was below 3 × 10⁻¹² mol/s for CO₂, 1 × 10⁻¹⁰ mol/s for H₂O and 6 × 10⁻⁷ W for enthalpy. Case 3C sets the refinement scale for that case. All signed endpoint differences and ranges are retained. [Balance closures and capture errors](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/case_results.csv) · [Refinement](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/refinement_3C.csv) · [Temperature taps](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/temperature_taps.csv) · [Checks](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/checks.json)

## Property scope and provenance

The eNRTL liquid supplies CO₂, MEA, H₂O, MEAH⁺, MEACOO⁻ and HCO₃⁻ in column order. True molar concentrations equal evaluator amounts per mole of apparent feed times the correlation apparent molar density. Fit A uses its nine true mole fractions and solved true molar density for concentrations. Both use the correlation for hydraulics. Conclusions apply to this enhancement-factor column on these seven pilot cases. Model-native calorics, species-resolved film transport and performance outside these conditions require separate comparisons.

Zhang is the released six-species reduction of Zhang, Que and Chen (2011). The local packet uses six fitted reaction parameters and the frozen-solvent activity derivative convention of that fit, with limited Gibbs–Duhem consistency. Upstream identifies Jou, Hilliard and Mamun VLE data and Jakobsen speciation data in both fits, Aronu VLE in the local fit, and Xu VLE in the Zhang fit. This study fitted no column parameters. [Parameter sources and validation](https://github.com/tannerpolley/Amine-Thermodynamics/blob/mea-enrtl-v0.1.0/analyses/mea_enrtl_evaluator/results/README.md)

The released wheel SHA-256 is `be59aa5d48300af1085cb5bee40241b85b9e1172be2c8daa7a3b4f7d02460e53`. The wheel verifies both preset JSON hashes before constructing the evaluators. [Wheel, preset, Engine, source, seed and data identities](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/provenance.json) · [Release](https://github.com/tannerpolley/Amine-Thermodynamics/releases/tag/mea-enrtl-v0.1.0)

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Reproduction

Run from the repository root. Copy the scripts into an empty directory to preserve the retained attempts and use a new set of output paths.

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010
replay=$(mktemp -d)
cp "$study"/{run,summarize,fixed_state,plot}.py "$replay/"
uv run --frozen python "$replay/run.py" --workers 4
uv run --frozen python "$replay/summarize.py"
uv run --frozen python "$replay/fixed_state.py"
uv run --frozen python "$replay/plot.py"
```

Each attempt retains its input settings, seed hash, wall time, exit status, log, solver diagnostics, adaptive state grid and 101-station profile. The two preparation logs record a pandas index error before either solver started. The initial complete pass is in `preparation_attempts/first_pass.tar.gz`. Its inlet field recorded solved boundary values. The reported pass records inputs before the solve and checks exact identity against dry-mass conversion.
