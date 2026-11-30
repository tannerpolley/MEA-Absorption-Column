# Axial mesh refinement for NCCC capture and Case 3C solvent flow

[Issue #103](https://github.com/tannerpolley/MEA-Absorption-Column/issues/103) asks why the finest retained meshes still move Case 7C capture and the Case 3C minimum solvent flow at 90% capture. [Issue #109](https://github.com/tannerpolley/MEA-Absorption-Column/issues/109) needs an axial method and mesh for the twelve-state article.

## Basis and comparisons

The capture ladders use the NCCC feeds and packing for 1C through 7C, fit A (Chapter 3 MEA), ePC-SAFT Engine 0.1.2 and the solved-state hydraulic density. The two finite-rate films differ in their Henry coefficient, and the enhancement-reference film uses the #94 equations. The 3C optimum uses the equilibrium-manifold film and scales all liquid feed species by the same factor at fixed loading, temperatures, gas feed and pressure. Capture is $100(1-\dot n_{\mathrm{CO_2,g,out}}/\dot n_{\mathrm{CO_2,g,in}})$. The design result is the minimum liquid feed as a percentage of 2.0880555556 kg/s at 90% capture. All axial ladders use the cosine grid $z_j/H=(1-\cos(\pi j/(N-1)))/2$. In the requests this is `end_clustering = 1.0`.

For $N=17,33,65,129,257$, the interval count doubles at each refinement. For consecutive signed changes `d_coarse` and `d_fine` with the same sign, the observed order is `log2(abs(d_coarse/d_fine))`. The conditional Richardson limit is the fine value plus `d_fine/(2**p - 1)`. The first-order limit sets `p = 1`. If consecutive changes disagree in sign, this calculation gives no order. A positive order by itself does not establish that a case has reached its asymptotic range.

The solver stopping threshold is the existing scaled residual limit of $10^{-7}$. The results and their physical checks are retained in each attempt. Discretization estimates come from matched grids and schemes. Differences from measured capture and tapped temperature are comparisons with the NCCC observations.

## Predictions tested

- The countercurrent upwind balance evaluates the shared source at the outlet state of each phase. Relative to the cell centre, the liquid bulk state is shifted by $-\Delta z/2$ and the gas state by $+\Delta z/2$. The resulting source bias is first order in cell width for a smooth solution. If it is responsible for the fine-grid shift, doubling the interval count should roughly halve that shift and a trapezoidal solve with the same equations and node positions should approach the upwind extrapolation faster.
- If a narrow front explains the case sensitivity, the gain or loss of uptake should be concentrated where the profiles separate. The difference in cumulative gas-phase CO₂ removal at two bed positions identifies that interval's contribution to the capture shift. The signed difference between the upwind gas-flow increment and the trapezoidal integral of its own nodal gas source diagnoses the effect of changing the source sampling at a fixed profile.
- If continuation chooses different solutions at the tested resolutions, independent starts on the same equations should return materially different certified profiles. Agreement across schemes and refinement supports a common limit, while a fixed-grid comparison of independent starts directly tests dependence on that start.
- If nine-point film quadrature causes the drift, holding the axial grid at 65 nodes and increasing the film quadrature to 17 should materially change capture. The transport declaration and solver setting both specify this change.

## Mechanism and mesh choice

Use **129 cosine-clustered nodes with conservative trapezoidal axial balances** for the article calculations. Keep the matched 65-node result for measuring the discretization error in each response. The seven-case finite-rate comparison below uses the ePC-SAFT free-CO₂ Henry coefficient. The 3C design comparison uses the equilibrium-manifold film. The design requests use an analysis-only change to permit the existing trapezoidal balances in the optimization.

### Case 7C

Upwind captures 84.48, 78.92, 74.80 and 72.61% at 17, 33, 65 and 129 nodes. The observed orders are 0.43 and 0.91. The last triplet gives 70.14% when extrapolated using the observed order and 70.43% with the formal first-order rate. On the same meshes, trapezoidal gives 70.4774% at 65 nodes and 70.4815% at 129 nodes. The matched scheme change and the nearly first-order change of the finer upwind grids identify axial source sampling as the dominant effect. At 129 nodes, the upwind capture is 2.13 percentage points above the trapezoidal result.

The change is concentrated in the upper bed. From 65 to 129 upwind nodes, cumulative removal below `z/H = 0.8` increases from 50.28% to 51.31% of inlet CO₂, while removal above that position falls from 24.52% to 21.30%. The net change is −2.19 points. In the trapezoidal 129-node solution, 52.81% is removed below this position and 17.67% above it. The upwind temperature peak shifts from 347.65 K at `z/H = 0.714` to 348.73 K at 0.778 and reaches 349.66 K at 0.854 with trapezoidal. The paired trapezoidal peaks differ by 0.02 K. On the 65- and 129-node upwind solutions, the difference between the discrete gas-flow increments and the trapezoidal quadrature of the nodal gas sources integrates to 2.35 and 1.10% of inlet CO₂ flow, respectively. This comparison uses each upwind solution's own nodal state.

At fixed 65-node upwind resolution, a feed-seeded solve with 17 film quadrature points changes capture by +0.00022 percentage points from the nine-point result. The sampled liquid temperatures differ by at most 0.0012 K. The initialization hypothesis was also tested with the film and nine-point quadrature held fixed. Starting the 65-node upwind solve from the 129-node trapezoidal profile recovers 74.800305% capture, the value from the archived 33→65 upwind ladder at the reported precision. The two starts tested the same discretized equation set and reached the same solution at that resolution.

The refined capture is 5.92 percentage points below the NCCC reported 76.4%. The liquid profile at the four packing taps from `z/H = 0.2` to 0.8 is 16.83–25.12 K above the measured temperatures. Those differences persist as the axial error decreases. Resolving axial discretization gives solution verification. The cause of the remaining discrepancy against the physical measurements is outside this comparison.

The equilibrium-manifold film gives 72.3195% and 72.3186% capture at 65 and 129 trapezoidal nodes, versus 77.11% and 74.71% on the matching upwind meshes. Both trapezoidal attempts pass numerical and physical certification. The corrected enhancement-reference film gives 80.0220% and 80.0219% capture at 65 and 129 trapezoidal nodes, compared with 83.86% and 82.02% on the matching upwind meshes. Both trapezoidal attempts meet the numerical stopping test, original bounds, and available material, energy, interface and boundary checks. The enhancement route does not implement the complete public physical certificate. Both runs start from the feed.

### Capture on the recommended mesh

The last column estimates the signed capture error of 129 trapezoidal nodes as the negative of the 65→129 change divided by three, assuming the leading second-order term. The measured refinement difference is also given because it does not need this assumption.

| Case | 65 nodes (%) | 129 nodes (%) | Change (pp) | Estimated 129-node error (pp) |
| --- | ---: | ---: | ---: | ---: |
| 1C | 98.3634 | 98.3628 | −0.0006 | +0.0002 |
| 2C | 94.7517 | 94.7518 | +0.0001 | <0.0001 in magnitude |
| 3C | 86.8255 | 86.8256 | +0.0001 | <0.0001 in magnitude |
| 4C | 87.4830 | 87.4821 | −0.0008 | +0.0003 |
| 5C | 90.7524 | 90.7506 | −0.0018 | +0.0006 |
| 6C | 69.0784 | 69.0787 | +0.0003 | −0.0001 |
| 7C | 70.4774 | 70.4815 | +0.0041 | −0.0014 |

### Case 3C minimum solvent at 90% capture

The upwind optimum rises through 92.630, 95.709, 98.068 and 99.651% of the reference flow. The observed orders are 0.38 and 0.57. The last-order extrapolation is 102.89% of reference flow and the formal first-order extrapolation is 101.23%. The difference between extrapolations warns against estimating the limit from this upwind triplet alone.

The trapezoidal optima are 101.160, 101.573 and 101.679% of the reference flow at 33, 65 and 129 nodes. The observed order is 1.96 and the conditional Richardson limit is 101.716%. The 129-node result is 2.12311 kg/s, about 0.037 percentage points of reference flow or 0.00077 kg/s below the estimated limit. At that optimum a one-point increase in the capture target corresponds to about 8.6 percentage points in reference solvent flow, from the design sensitivity. This is why the capture bias in an upwind simulation has a larger proportional effect on the optimum. The optimum is inside the liquid-scale bounds and the capture constraint is active with a positive multiplier.

### Agreement with the NCCC capture measurements

Refinement changes the fit-A mean absolute capture error by film. Over 1C–7C, from 17 to 129 upwind nodes, the finite-rate film with the N₂O analogy rises from 3.43 to 3.61 points. The finite-rate film with the ePC-SAFT Henry coefficient falls from 4.08 to 3.55 points overall and rises from 3.24 to 3.55 points over the last refinement. The equilibrium-manifold film drops from 7.06 to 4.52 points, and the corrected enhancement-reference film drops from 9.70 to 7.37 points. The 129-node trapezoidal MAE for the finite-rate ePC-SAFT Henry film is 3.85 points. The refined capture therefore explains differences in agreement that arise when axial errors partly offset physical-model error. See `summary.json` for all changes, orders and conditional extrapolations.

## Bounded refinements and open questions

The 257-node 7C upwind run reached the 1,200 s wall limit in the global solve and returned its initialization checkpoint. The upwind and trapezoidal 257-node 3C design runs ended with SIGTERM in the global solve after 1,625 and 406 s, respectively. The 5C solve also ended with SIGTERM and completed when restarted with the same solver settings and inputs. The 3C interrupted runs contain no candidate optimum. The 7C wall-limit record gives no final residual or constraint violation. The sending process for the three SIGTERMs was not identified. The 8-second CPU sample from the 3C upwind run shows 68% of sampled CPU time in the native Engine library. The 129-node upwind 7C archive spends 386 of its 399 s inside the NLP, with 231 s evaluating its Jacobian and 155 s evaluating its constraints. Those timings identify the expensive work on the completed 129-node case. The 257-node timeout gives no per-iteration timing with which to identify the cause of its extra runtime.

The probes used 2.11 CPU-hours, including interrupted attempts, the bounded timeout and request refusals. Per-attempt wall times, CPU times and stopping diagnostics are in `summary.json` and the neighboring logs.

The diagnosed bias and the bounded trapezoidal sequences establish the axial behavior of the tested cases. The original 1C enhancement feed-start difficulty remains unexplained. The tests do not establish uniqueness of the predicted states over all starts and perturbations. The other-film seven-case errors require their own matched-grid comparisons.

## Reproduction

Run commands from the relevant checkout root using `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`. Every solver request records `execution.wall_limit_s`, the number of threads and its output directory. Each neighboring log records elapsed and CPU time from GNU `time`. The attempt files also retain the worker output, including the IPOPT log and stopping diagnostics.

The archived fit-A transport declarations pin the property file before #95 (SHA-256 `861ab559654d572fe0fad7f628f6dfaedeec624cff1559395e08023a1c04c8f3`). The initial attempts at `158b42d` refuse the changed file during input resolution. The matched reruns use a detached checkout at `40215db` with these declarations unchanged. The intervening #95 diff in that property file changes the separate correlation-enthalpy function. The twelve-state energy balance consumes ePC-SAFT total enthalpy. Archive the data requested by the probes from `158b42d` into the older checkout at the same repository-relative paths and run `bash scripts/setup_environment.sh` to verify and install the pinned wheel. The q17 transport declaration uses the same case, property and thermodynamic input identities, with a relative thermodynamic-input path appropriate to its directory.

For an exact request, run `uv run --frozen python -c 'import json,sys; from mea_absorption_column.column import run_column; run_column(json.load(open(sys.argv[1])))' <request.json>` in a fresh output directory and redirect stdout and stderr to a log. `run_probe.py` generates these requests from earlier ones. `uv run --frozen python analyses/nccc_validation/results/runs/issue103_mesh/summarize.py` regenerates `summary.json` from the retained runs.

The trapezoidal design requests use the separately retained `trapezoidal_design.patch` in the detached checkout. It makes the existing design input validation permit the trapezoidal axial method for the twelve-state equilibrium-manifold film. The design equations, inlet scale, bounds, scaling, nonlinear solve and certification are identical to those for the upwind design. The patch was used only for these diagnosis runs. Review it before adopting the method for subsequent design work.

The fitted thermodynamics use Engine commit `10b6a052768833e38cb6ee24ebe2098fa1dd5834` and wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`. The file `engine_integration.log` records the final-mode verification. The engine phase solves use MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
