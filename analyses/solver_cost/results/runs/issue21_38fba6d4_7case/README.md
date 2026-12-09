# NCCC species-film replay on ePC-SAFT `38fba6d4`

All seven pairs passed numerical and physical parity. The candidate used less CPU and wall time in every measured species solve. Summed across the seven individual attempts, CPU time fell from 1,082.0 to 821.0 s (24.1%) and wall time from 1,167.7 to 823.5 s (29.5%). These sums describe per-case cost on the shared host. The observed reduction in the Jacobian timer (37.0%) and the film-action timer inside IPOPT (35.8%) shows where most of the elapsed-time savings occurred. [Timing figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/timing.png) · [Per-attempt measurements](measurements.csv).

| Case | Axial nodes | Wall time (s) | CPU time (s) | IPOPT iterations | Candidate CO₂ capture (%) | Scaled residual, infinity norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1C | 33 | 161.5 → 86.7 | 134.5 → 86.5 | 6 → 6 | 97.7732 | 2.3e-8 → 9.0e-8 |
| 2C | 33 | 126.9 → 89.9 | 125.2 → 89.8 | 6 → 6 | 93.8442 | 3.2e-8 → 3.5e-8 |
| 3C | 33 | 111.3 → 92.3 | 109.9 → 92.0 | 5 → 6 | 88.4887 | 2.2e-8 → 5.2e-8 |
| 4C | 33 | 122.4 → 97.1 | 121.8 → 96.9 | 6 → 6 | 89.5734 | 1.4e-8 → 1.5e-8 |
| 5C | 33 | 102.6 → 85.0 | 102.3 → 84.9 | 5 → 5 | 90.6531 | 1.6e-8 → 1.1e-8 |
| 6C | 65 | 285.9 → 195.0 | 258.7 → 194.6 | 6 → 6 | 72.6688 | 1.5e-8 → 2.4e-8 |
| 7C | 65 | 257.0 → 177.5 | 229.5 → 176.4 | 5 → 5 | 73.6619 | 3.6e-8 → 3.0e-8 |

Arrows give baseline → candidate. Every capture difference was below `1e-9` percentage points and every liquid and gas tap difference below `1e-9` K. The largest candidate scaled column residual was `9.0e-8` against `1e-7`, and the largest scaled film defect was `3.5e-8` against `1e-6`. At the fifth 3C iteration, the baseline scaled primal violation was `2.21e-8`. The candidate returned `1.29e-7` at that iteration and reached `5.23e-8` at iteration six. The CSV reports the signed capture difference and both phase tap maxima for each case. [Parity results](parity.csv) · [Baseline 3C IPOPT log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/baseline/3C/3C-33-1-species-1.json) · [Candidate 3C IPOPT log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/3C/3C-33-1-species-1.json).

## Case basis

The twelve-state species film uses the Fit A NCCC inputs. Cases 1C–5C use 33 axial nodes and Cases 6C–7C use 65, with cosine-clustered trapezoidal collocation, 96 film cells, a film rate multiplier of 0.5902 and `liquid_density_source=solved_state`. Both wheels generate their own reduced-film seed from the feeds on the target mesh. The column requires the accepted seed to have the same Engine identity as the species solve. Each seed and species request has a 1,000 s wall limit from the retained case request and runs in an isolated worker. [Issue #21](https://github.com/tannerpolley/MEA-Absorption-Column/issues/21).

The first candidate requests stopped during configuration with `Solvent Engine identity differs from column pin`. Their archived Fit A declarations named `10b6a052`. The completed campaign uses a copy of the thermodynamic declaration with the `38fba6d4` identity and copies of the transport declarations linked to its new path and SHA-256. The parity calculation compares the contents of both sets of declarations apart from those identity and link fields, and checks the resolved hashes of the remaining inputs. [Candidate preflight attempts](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate_preflight) · [Candidate declarations](candidate/inputs).

| Engine 0.1.2 commit | Wheel SHA-256 | Film pressure first actions |
| --- | --- | --- |
| `10b6a052768833e38cb6ee24ebe2098fa1dd5834` | `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875` | Scalar fallback |
| `38fba6d496b64f932c3235359f86fc4ffa7393cf` | `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1` | Native `Mixture.pressure_first_actions` |

## Measurement and numerical checks

The Issue #21 timer covers configuration resolution, the verified worker, initialization, IPOPT, certification and writing the attempt. CPU time sums user and system time for the launcher and worker. The species timing starts after seed generation. The measurements retain both stage times, both linear solvers where reported, and launch and peak load. Per-attempt JSON retains IPOPT statistics, load samples at approximately two-second intervals and links to the compressed numerical results. The parity checks compare the same physical inputs, capture within 0.0001 percentage points, and liquid and gas temperatures within 0.01 K at the retained NCCC tap positions. Both wheels use the existing column residual, bounds, and physical checks. [Timer](../../../scripts/benchmark.py) · [Measurements](measurements.csv) · [Parity checks](parity.csv).

The baseline completed before the environment switched to the candidate. An interruption stopped the baseline 4C species solve and 5C seed before either returned a solved profile. Only 4C and 5C were resumed. The host was shared, with up to three concurrent workers and one thread per worker for each numerical library. The initial one-minute load cutoff of 8 blocked launches while the 32-thread host had 45–69% idle CPU in sampled intervals. The timed species comparison used a launch ceiling of 16 on both wheels. The earlier launch refusals are in the baseline records. CPU and wall times are single observations for each case and wheel. Run-to-run timing variability remains unmeasured by this campaign. [Baseline host](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/baseline/machine.json) · [Candidate host](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/machine.json).

Baseline species attempts launched at one-minute loads of 6.22–15.09 and peaked at 16.38. Candidate attempts launched at 8.45–10.21 and peaked at 15.63. The measured CPU reduction was smaller than the wall-time reduction, with the biggest wall-to-CPU gaps on baseline 1C, 6C, and 7C. The seven pairs used the same worker settings, and differences in background load affect the observed wall times. All 28 timed seed and species solves completed and passed. Seven earlier preflight refusals and two load-gated launches remain in the measurements. [Per-attempt measurements](measurements.csv).

The Engine's liquid equilibrium uses MA57. Outer column IPOPT uses MUMPS. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

The candidate setup used the hash-verified wheel from Amine-Thermodynamics. The lock check and final integration check passed, and the focused suite reported `76 passed in 78.44s (0:01:18)`. [Candidate verification](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/verification_candidate.log) · [Baseline integration check](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/verification_baseline.log) · [Setup fixtures](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/issue21_38fba6d4_7case/verification_setup_fixture.log).

The seven-case result awaits independent review and investigator promotion.

## Reproduction

Use a disposable checkout with the baseline revision `3bc5216bb3c131aec4fb25fac0bb8d8a805b992d` and a separate checkout of this benchmark commit. Set `benchmark_checkout` to the absolute path of the latter. Run both wheels from the same disposable checkout so the resolved input paths match. The candidate setup uses an available local wheel if the validation release is unpublished. Both runs need the configured `EPCSAFT_HSL_LIBRARY`.

```bash
out="$PWD/analyses/solver_cost/results/runs/wheel_replay"
driver="$benchmark_checkout/analyses/solver_cost/scripts/wheel_replay.py"

bash scripts/setup_environment.sh
agent-heavy uv run --frozen python "$driver" "$out/baseline" scalar --load-limit 16

git switch --detach "$(git -C "$benchmark_checkout" rev-parse HEAD)"
bash scripts/setup_environment.sh
agent-heavy uv run --frozen python "$driver" "$out/candidate" batched --load-limit 16
uv run --frozen python analyses/solver_cost/scripts/summarize_wheel_replay.py "$out"
uv run --frozen python analyses/solver_cost/scripts/plot_wheel_replay.py "$out/parity.csv" "$out/timing.png"
```
