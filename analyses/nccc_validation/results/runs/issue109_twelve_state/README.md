# Twelve-state absorber studies

[Issue #109](https://github.com/tannerpolley/MEA-Absorption-Column/issues/109) adopts the #103 conservative trapezoidal balance with 129 cosine-clustered nodes and a matched 65-node refinement check. The lead film is finite rate with the ePC-SAFT free-CO₂ Henry coefficient. All comparisons use fit A and the pinned ePC-SAFT Engine 0.1.2.

The planning estimate is 13 CPU-hours before retries. A full four-node ladder was budgeted at 77 + 101 + 120 + 450 s per fresh condition, using the coarse timings in #109 and upper fine-grid timings from #103. The 56 full ladders would cost 11.6 CPU-hours. Six direct enhancement pairs add about one CPU-hour. The #103 lead-film, manifold 7C, corrected enhancement 7C, and minimum-solvent pairs are reused by reference. The enhancement 7C records identify revision 158b42d, which includes #94. The other reused records identify 40215db, with the retained design patch for the optimization. The #94 divisor change affects the enhancement film only. The intervening property-file change affects the correlation enthalpy unused by these twelve-state balances.

The first batch started at load averages 7.37, 9.31 and 11.40 with 19 GiB available. Each solve uses one thread and records its wall limit, request, attempt and GNU time log. Run records remain available for refused and interrupted attempts.

## Comparisons

Case 3C operating perturbations use liquid mass flow multipliers 0.9 and 1.1 at fixed loading, lean loadings 0.225 and 0.275 mol CO₂ per mol MEA at fixed loaded mass flow, and lean inlet temperatures 313.15 and 323.15 K. The reference loading and temperature are 0.25 and 318.15 K. These values follow the published nine-species study design recorded in `docs/scientific/latex/sections/methods.tex` E7–E9. All perturbations start their own retained-profile ladder with the exact case and input identities for that condition.

The MEA–water and CO₂–water liquid binary interaction laws use multipliers 0.95 and 1.05 on their full temperature dependence. The R4 and R5 branches add the natural logarithm of each multiplier to the constant term of the corresponding equilibrium log polynomial. All cases retain the twelve-state vapor parameters. The copied-parameter unity case retains byte-identical parameter and reaction contents for comparison against the original fit-A inputs.

The transport comparisons multiply viscosity, free molecular CO₂ diffusivity, or the liquid-side CO₂ coefficient by 0.9 and 1.1, one at a time. Viscosity affects hydraulics and the film expressions. Diffusivity affects the coefficient and molecular mobility. The change to the liquid-side coefficient enters the film thickness and resistance. The unity case supplies all three multipliers explicitly.

The density comparison changes only the density used for hydraulic volume, holdup, interfacial area and pressure drop, and consequent transport calculations. The humidity comparison uses PC-SAFT saturation at the case inlet temperature, pressure and reported dry composition. The dry-mass comparison holds that saturation and dry gas composition fixed while normalizing the dry species mass to the reported flow. Both contrasts use the same twelve-state vapor parameters inside the absorber. The NCCC report leaves the moisture basis of its gas flow unspecified.

## Records and reproduction

The baseline summary traces each capture, sampled temperature maximum and boundary comparison to its attempt. The computed temperature comparisons interpolate the native profiles at the five reported taps per case, from the bottom of the packing. The sensitivity responses subtract the unperturbed prediction on the same grid. Their difference from 65 to 129 nodes measures numerical resolution of the response. The seven dry-gas conditions also report dry minus wet at the same PC-SAFT saturation.

To replay one solve from the repository root, use the retained `n*.request.json` with a fresh output directory and the same wall limit. Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` and redirect the command output to a new log.

```bash
uv run --frozen python -c 'import json, sys; from mea_absorption_column.column import run_column; run_column(json.load(open(sys.argv[1])))' request.json
uv run --frozen python analyses/nccc_validation/results/runs/issue109_twelve_state/summarize_studies.py
uv run --frozen python analyses/nccc_validation/results/runs/issue109_twelve_state/case_3c_profiles.py
uv run --frozen python analyses/nccc_validation/results/runs/issue109_twelve_state/render_study_figures.py
uv run --frozen python analyses/nccc_validation/figures/twelve_state/scripts/render.py --table /path/to/twelve_state_capture.tex
```

The renderer's `--table` option accepts any writable file path.

The Case 3C design summaries in `analyses/absorber_optimization/results/runs/issue109_twelve_state/` identify the original certified #103 attempts. The 65- and 129-node values are 2.12089 and 2.12311 kg/s at 90% capture, with the capture constraint active and positive multipliers at both meshes. Their difference is +0.00222 kg/s.

The pinned Engine commit is `10b6a052768833e38cb6ee24ebe2098fa1dd5834` and its wheel SHA-256 is `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`. The phase calculations use MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Starting-profile diagnosis

The N₂O Henry Case 1C feed start at 17 trapezoidal nodes stopped in IPOPT restoration after 34 iterations. Its primal residual plateau was 0.048 against the 10⁻⁷ target. The unscaled liquid-water balance defect was 0.303 mol/s in cell 8, near z/H = 0.5, against 64.66 mol/s inlet liquid water. The other material rows, interface equations and original bounds did not account for that defect.

To test start dependence, the same inputs were solved at 17 upwind nodes and then used to initialize the unchanged 17-node trapezoidal problem. The upwind start reproduced the archived 18-iteration solve. The trapezoidal retry converged in five iterations with scaled residual 5.25 × 10⁻⁸ and liquid-water conservation restored. This locates the failure in the feed-start path to an infeasible restoration endpoint. The retry uses the public retained-profile check. The initial attempt, upwind probe and trapezoidal retry remain under `baseline/finite_rate/1C/`.

## Baseline results

All 28 case and film comparisons have 65- and 129-node values. All accepted finite-rate and manifold profiles passed full physical certification. The enhancement profiles passed the available material, energy, interface, boundary and original-bound checks. The public enhancement calculation does not provide the full physical certificate.

| Film | Capture MAE at 65 nodes (pp) | Capture MAE at 129 nodes (pp) | Change (pp) |
| --- | ---: | ---: | ---: |
| Finite rate, ePC-SAFT Henry | 3.8514 | 3.8507 | −0.0008 |
| Finite rate, N₂O Henry | 3.9220 | 3.9202 | −0.0018 |
| Equilibrium manifold | 4.6983 | 4.6914 | −0.0070 |
| Enhancement reference | 6.8872 | 6.8848 | −0.0024 |

For the lead film, 3C capture is 86.8256% at 129 nodes, 2.6744 points below observation and 0.00008 points above its 65-node value. Case 7C gives 70.4815%, 5.9185 points below observation and 0.00407 points above its 65-node value. Its upper four liquid temperatures are 16.83–25.12 K above the observed taps. Refinement verifies the numerical scale of these predictions. The NCCC comparisons test physical agreement on the stated wet-flow reading and fixed packing and inlet conditions.

The slowest baseline solve was enhancement 5C at 129 nodes, 577 s with 58 IPOPT iterations and a final scaled residual of 1.70 × 10⁻⁹. Its constraint and Jacobian evaluations took 226 and 346 s. The 65-node solve took 137 s with 27 iterations. The larger graph and more iterations account for the runtime increase. The figures and table consume the 129-node predictions and the 65-node values remain available as a paired error check.

The article comparison CSV locates the original statements in `d1e4899`. The LaTeX build used a disposable copy and its prescribed Better BibTeX projection. The same overfull box at line 106 appeared in both the base and revised builds. The revised table and figure added no warnings.

## Density, humidity and reported gas-flow basis

The correlation density raises capture by 0.004–0.101 percentage points across Cases 1C–7C. The largest response change with refinement is 0.00009 points. At fixed reported wet mass, switching from the correlation to PC-SAFT inlet saturation changes capture by −0.0046 to +0.0016 points and the sampled liquid-temperature peak by at most 0.005 K.

At fixed PC-SAFT saturation, the dry-mass reading increases the inlet dry species flow by about 5% and lowers capture in all seven cases by 0.048–1.831 points. The largest response changes by 0.0069 points with refinement and occurs in 7C. The 3C response is −1.284 points with a 0.00061-point refinement change. Its predicted capture decreases to 85.54% against 89.5% observed. The two readings bound a sensitivity to an unspecified experimental input and preserve the same bulk vapor property model.

The density response comes from its hydraulic use. The humidity and gas-basis responses combine new inlet molar flows and a column prediction for each reading. The dry-mass figure subtracts the wet-mass prediction at the same PC-SAFT saturation. The accompanying CSV also retains the joint dry-mass and saturation difference from the correlation-humidity baseline.

## Case 3C operating response

The lean-loading steps from 0.25 to 0.225 and 0.275 mol CO₂ per mol MEA change capture by +4.806 and −6.196 points, respectively, at fixed loaded liquid mass flow. Liquid flow multipliers of 0.9 and 1.1 change capture by −1.433 and +0.928 points. The inlet-temperature probes at 313.15 and 323.15 K change capture by +0.125 and −0.074 points. The largest 65→129 change in any of these responses is 0.00113 points. The ±5 K inlet-temperature probes are small relative to the baseline Case 3C miss of −2.674 points at 129 nodes. Loading has the largest capture response among these discrete operating changes.

The 0.275 loading case initially stopped during interface initialization. It evaluated the CO₂ flux residual at log-loading 0 as −0.0367 mol/(m² s). At the upper bracket endpoint 0.9, the evaluated `G - Dm` was −2.86 × 10⁻⁷ mol/(m s), so the positive conductance guard refused the endpoint before IPOPT. The same equations give flux residuals −0.00849 and +0.01383 mol/(m² s) at 0.5 and 0.7, with positive conductance differences at both. Reducing the upper endpoint to 0.7 located the initial root at 0.595. The 17-, 33-, 65- and 129-node solves passed numerical and physical checks. The case feeds, film equations and stopping criteria are identical across the refusal and retry. See `operating/loading_0.275/interface_bracket.log` and the adjacent attempts.

## Case 3C thermodynamic sensitivity

At multipliers 0.95 and 1.05, the MEA–water binary law changes capture by −1.062 and +1.001 points, and the CO₂–water law by −0.539 and +0.528 points. The R4 equilibrium constant gives +0.444 and −0.430 points. R5 gives +0.648 and −0.634 points. The largest change of a capture response between 65 and 129 nodes is 0.00030 points. The largest sampled peak-temperature shifts also come from the MEA–water law, −0.251 and +0.243 K. These are one-at-a-time predictions at the declared perturbation sizes. The study does not estimate parameter uncertainty.

The byte-identical parameter and reaction copies reproduce 86.83% capture at both meshes at 0.01% printing precision. The selected parameters preserve their original fit-A identities in the baseline and identify each altered coefficient and reaction in the corresponding perturbation.

## Case 3C transport sensitivity

At multipliers 0.9 and 1.1, viscosity changes capture by +0.666 and −0.654 points, free molecular CO₂ diffusivity by +0.577 and −0.593 points, and the liquid-side CO₂ coefficient by −1.874 and +1.439 points. The largest change across the two meshes is 0.00021 points. The sampled peak-temperature shifts are at most 0.203 K.

At the 1.1 diffusivity multiplier the median manifold resistance increases by 7.9% and the kinetic resistance falls by 2.9%, evaluated on matched axial nodes. The change in liquid resistance runs through both film thickness and conductance. The lower capture predicted by the higher diffusivity comes with higher manifold resistance in this finite-rate film. The transport closures remain correlated inputs, and these discrete responses are conditional on the selected model and feed.

The original 129-node transport unity run ended with campaign exit 143 (SIGTERM). The prepared attempt has no returned profile or numerical residual, and the signal sender is unidentified. Its request, empty worker log and interruption record remain in `analyses/transport_sensitivity/results/runs/issue109_twelve_state/transport/unity_1.0/`. The unchanged restart from the same accepted 65-node seed converged in 121 s and passed full physical certification. The three explicit unity multipliers reproduce 86.83% capture on both meshes at 0.01% printing precision. The fixed-state check in `tests/test_conserved_assembly.py` compares the residual vector and implied liquid CO₂ flux exactly and verifies that increasing `k_L` increases the liquid flux at that fixed state.

## Numerical and runtime checks

The retained comparison contains 28 baseline film and case pairs, 43 perturbation or control pairs, and the 3C design at both meshes. All 144 selected results meet the scaled numerical stopping criterion. Full physical certificates accompany 130 results, and the enhancement-specific material, energy, interface, boundary and original-bound checks accompany the other 14.

The inventory contains 240 new attempts, including the original 1C feed start, the 0.275 initialization refusal and the interrupted transport control. The 239 timed attempts used 6.12 CPU-hours. The untimed attempt ran for at most about two minutes before the interruption was observed. New 129-node runs took 89–579 s wall time. The individual timings and failure records are in `attempts.json`. This campaign used the shared machine, and the separately controlled timing study is #21.

The complete test suite passed 349 tests with two warnings. The final Engine integration check passed the wheel identity and package-mode checks. The matched-grid check verified that the two resolutions of each comparison used the same physical inputs, model and dependency identities.
