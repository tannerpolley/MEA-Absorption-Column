# Issue 19 Slice A

The Case 3C comparison tests whether the twelve-state solver returns the same discrete solution from the default start and three prescribed absorption profiles. The SRP-LG7 comparison measures the change from 33 to 65 axial nodes for a synthetic case.

Both studies use the [Fit A thermodynamic declaration](../../../../solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs/thermodynamics.json), parameter packet MEA_A_196faf11, and ePC-SAFT 0.1.2 at Engine commit `38fba6d496b64f932c3235359f86fc4ffa7393cf`. The verified wheel SHA-256 is `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. The formulation is the twelve-state conserved column with a finite-rate film and ePC-SAFT free-CO₂ Henry basis. The solver uses trapezoidal axial balances, cosine-spaced axial nodes, nine film quadrature points, a scaled residual tolerance of 1 × 10⁻⁷, and a 60-iteration limit. Each solve uses one thread.

## 3C starting profiles

All four starts converged to **86.82524% capture** and passed the original bounds, capture-direction, material, energy, interface, boundary and charge checks. Across all six pairs, the maximum differences were 1.9 × 10⁻⁷ percentage points in capture and 2.2 × 10⁻⁸ K across liquid and gas temperatures at the five NCCC taps. The pairwise limits were 0.01 percentage points and 0.01 K, respectively. The largest absolute scaled state difference over all grid nodes and all pairs was 5.1 × 10⁻⁸.

The [3C transport declaration](../../../../solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs/3C.transport.json) links the same case inputs and feed-derived scales for all four starts. With height measured upward, the linear starts reduce gas CO₂ and increase liquid CO₂ by the prescribed transfer while holding the gas-minus-liquid CO₂ flow constant along the column. Both temperatures receive the prescribed parabolic bulge. The gas temperature also ramps from the gas feed value to the liquid feed value. The interface loading state starts at zero. Tap estimates use linear interpolation of the solved nodal temperatures at the [retained NCCC elevations](../../../../species_film/results/runs/seven_case/temperature_taps.csv).

| Start | Seed capture (%) | Bulge (K) | Iterations | Wall (s) | CPU (s) | Scaled residual ∞ | Initial scaled L² | Initial scaled ∞ | Film refusals during trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | — | — | 10 | 86.0 | 85.8 | 1.1 × 10⁻⁹ | 0 | 0 | 0 |
| S0 | 0 | 0 | 15 | 124.4 | 124.2 | 2.9 × 10⁻¹¹ | 3.88 | 0.676 | 3 |
| S1 | 50 | 30 | 9 | 79.0 | 78.7 | 6.1 × 10⁻¹² | 4.46 | 0.676 | 1 |
| S2 | 99 | 0 | 12 | 101.8 | 101.6 | 3.8 × 10⁻⁸ | 5.75 | 0.990 | 1 |

Initial distances are norms of the differences from the default nodal state after scaling each state by its common feed-derived scale. The five film warnings were rejected IPOPT evaluations of trials with nonpositive film `G - D m`. Each solve recovered, with zero recorded native thermodynamic call failures. The unedited worker stderr is in each attempt record. Agreement establishes insensitivity to these four starts on this grid and input basis.

## Synthetic SRP-LG7 mesh refinement

The [SRP-LG7 row](../../../../../src/mea_absorption_column/data/SRP_method_cases.csv) supplies L/G = 7, gas flow = 20 mol/s, lean loading = 0.25 mol CO₂/mol MEA, unloaded MEA mass fraction = 0.30, inlet gas CO₂ mole fraction = 0.10, liquid and gas inlet temperatures of 315 and 320 K, inlet pressure of 109,180 Pa, and one bed. The [case declaration](inputs/SRP-LG7.case.json) uses the repository's legacy ratio conversion for gas water, N₂ and O₂. The 0.64 m diameter is NCCC geometry. The 6.0 m bed and MellapakPlus 252Y packing complete a synthetic numerical-verification case with no measured capture or taps.

The earlier seven-state ideal-Henry shooting and collocation results gave 90.17% and 89.95% capture, respectively. Their different model physics limit their use to context for the method comparison. [Legacy comparison](../../../../nccc_validation/results/final/reports/solver_method_contrast_srp_3c.md).

The 33-node feed start reached the iteration limit with a scaled residual of 0.0100 and an interface certificate residual of 0.00287. Its initial vapor energy defect was 231 on the column's scale. At the returned state, the largest residual was again in the vapor energy balance, in the cell from 3.87 to 4.15 m. The [endpoint probe](SRP-LG7-endpoint-probe.json) estimated a scaled Jacobian condition number of 2.9 × 10⁸. The full and half Newton steps left the state bounds. The quarter step stayed inside the bounds and increased the residual to 9.72.

The linear start tested whether approximating the temperature and CO₂ transfer of the returned profile would help. Its 97.5% capture and 36 K bulge reduced the 33-node seed's vapor energy defect from 231 to 222 and the vapor CO₂ balance defect from 2.61 to 1.66. The feed-state flux guesses left a large initial energy mismatch. [Original equations at both 33-node starts](SRP-LG7-start-residuals.json).

All four direct SRP-LG7 attempts returned candidate profiles at the 60-iteration limit. Each missed the original-equation and physical-certificate gates.

| Nodes | Start | Wall (s) | Candidate capture (%) | Scaled residual ∞ | Largest scaled certificate residual |
| ---: | --- | ---: | ---: | ---: | ---: |
| 33 | Default | 513.3 | 97.53 | 0.0100 | 0.00287 |
| 33 | Linear | 486.6 | 98.42 | 0.00684 | 0.00192 |
| 65 | Default | 1087.3 | 98.24 | 3.74 | 1.08 |
| 65 | Linear | 957.2 | 96.33 | 0.0298 | 0.00945 |

Source continuation tested whether ramping the differential sources would avoid the large initial defect. It used the existing case-declared start, beginning from the exact zero-source solution and increasing the multiplier by 0.125 with a minimum retry step of 0.03125. The physical certificates are evaluated at the full source multiplier of one. Each continuation stage retains the 60-iteration limit.

Both continuations reached the full sources in eight stages and passed every certificate, with zero film trial refusals and zero native call failures. The 42 iterations include seven iterations at the full source multiplier.

| Nodes | Capture (%) | Rich loading (mol CO₂/mol MEA) | Peak liquid (K) | Peak gas (K) | Iterations | Wall (s) | CPU (s) | Scaled residual ∞ | Largest scaled certificate residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 33 | 92.8567 | 0.36818 | 353.514 | 353.530 | 42 | 352.4 | 351.7 | 6.9 × 10⁻¹² | 3.2 × 10⁻¹³ |
| 65 | 92.9400 | 0.36829 | 353.496 | 353.457 | 42 | 726.7 | 709.6 | 1.3 × 10⁻¹⁰ | 1.4 × 10⁻¹¹ |

Refinement increased capture by **0.0833 percentage points** and rich loading by 0.000106 mol CO₂/mol MEA. The liquid and gas nodal peak temperatures decreased by 0.018 K and 0.073 K. At shared nodes, the largest absolute temperature shifts were **1.50 K liquid and 1.99 K gas**. Peak values are more stable than the temperature profile across these two meshes. The two liquid peaks exceed the Engine's 353.15 K working-range advisory by about 0.35 K and remain inside the declared column temperature bounds.
## Retained records and replay

The [attempt table](attempts.csv), [3C pairwise table](3C-pairwise.csv) and [summary](summary.json) are computed from the retained attempt records. The [profile figure](profiles.png) shows the distinct 3C gas CO₂ starting profiles and the shared-node temperature differences for SRP-LG7. The attempts include the request and resolved configuration, feed scales, initial and final profiles, numerical checks, physical certificates, solver statistics and worker output.

The [feed-state Engine probe](linear_solvers.json) returned MA57 for both cases, and the [CasADi IPOPT plugin probe](linear_solvers.log) reported MUMPS 5.4.1. The reduced-film column worker records iterations and residuals at its quiet print level. Solver identities here come from the separate probes of the same installed defaults.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

The solve times include the verified worker and post-solve checks. CPU time sums parent and child process CPU. Liquid thermodynamic actions, including their nested native solves, dominate the measured time. The 33-node mesh and Engine action reuse limit this work. The two SRP-LG7 meshes use the same physical inputs and feed-derived scales.

From the repository root, copy the scripts to a new run directory to replay without overwriting retained attempts.

```bash
study=analyses/bvp_solution_methods/results/runs/issue19_slice_a_starts_srp_lg7
mkdir -p .tmp_local
replay=$(mktemp -d .tmp_local/issue19_slice_a_replay.XXXXXX)
cp "$study"/{run_study,diagnose_srp,summarize,plot_profiles}.py "$replay/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --frozen python "$replay/run_study.py" prepare
printf '%s\n' 3C-default 3C-S0 3C-S1 3C-S2 SRP-LG7-n33 SRP-LG7-n65 |
    xargs -P 4 -n 1 uv run --frozen python "$replay/run_study.py"
uv run --frozen python "$replay/run_study.py" prepare-srp-retries
uv run --frozen python "$replay/diagnose_srp.py"
printf '%s\n' SRP-LG7-n33-linear SRP-LG7-n65-linear SRP-LG7-n33-continuation SRP-LG7-n65-continuation |
    xargs -P 4 -n 1 uv run --frozen python "$replay/run_study.py"
uv run --frozen python "$replay/run_study.py" probe-linear-solvers > "$replay/linear_solvers.log" 2>&1
uv run --frozen python "$replay/summarize.py"
uv run --frozen python "$replay/plot_profiles.py"
```

The 3C worker wall limit is 600 s. The SRP-LG7 worker wall limit is 1,200 s. Results await independent review.

## Checks

- The full test command returned 445 passes and nine passing subtests. Two warnings came from the thermodynamic low-temperature test and the legacy transport probe.
- The Engine final integration command verified the installed non-editable wheel and its pinned archive hash.
- The default resolved configuration dictionaries and hashes matched their pre-change values exactly for both the undeclared and declared Fit A 3C requests.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen pytest -q -p no:cacheprovider tests analyses/bvp_solution_methods/tests
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
git diff --check
```
