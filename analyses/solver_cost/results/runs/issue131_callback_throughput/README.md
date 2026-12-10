# Issue 131 callback throughput

The comparison tests the same dimensionless column and capture-island equations
with three callback changes. Film property lookups use state-only liquid
values, the first loading-path endpoint reuses the bulk liquid state, and
the species-film neutral factors batch their independent first actions. The
standalone loading path still returns enthalpy for MDEA qualification.

## Results

All 30 timed solves returned `Solve_Succeeded` and passed the workload's
physical and scaled KKT certificates. Each timing row has five accepted
pairs. Brackets are the first and third quartiles. The JSON summary also
contains the full ranges, paired speedup estimates and raw solve differences.

| Workload | End-to-end A → B, s (IQR) | IPOPT A → B, s (IQR) | Native action calls A → B | Wall-time result |
| --- | ---: | ---: | ---: | --- |
| NCCC 3C species film | 113.16 [108.78, 122.95] → 114.68 [109.95, 118.32] | 95.46 [89.43, 102.43] → 96.74 [92.62, 99.52] | 45,936 → 43,560 (−5.2%) | No measurable gain |
| B31B 17×17 enhancement | 13.45 [13.31, 13.54] → 13.65 [13.45, 13.67] | 9.20 [9.16, 9.41] → 9.25 [9.22, 9.42] | 12,969 → 12,969 | No measurable gain |
| B31B 33×33 mixed-film diagnostic | 57.18 [56.96, 57.27] → 49.88 [48.76, 50.54] | 46.91 [46.56, 46.92] → 40.53 [40.08, 41.65] | 60,251 → 47,983 (−20.4%) | 12.8% lower median (1.15×) |

The mixed-film wall-time runs ranged from 55.85 to 60.10 s on A and
47.99 to 51.83 s on B. Counted native actions and equilibrium calls
accounted for about 88% of A's median wall time. Enthalpy value calls fell
from 13,258 to 5,338. NCCC pressure actions at the film cells remained
the dominant cost. The 17×17 IPOPT graph already pruned the unused
surface enthalpy callbacks.

| Fixed-iterate replay | Distinct vectors | Max scaled residual difference | Max scaled `jac_g` difference | Max capture / scaled duty difference |
| --- | ---: | ---: | ---: | ---: |
| NCCC 3C species film | 2 | 0 | 0 | 0 / — |
| B31B 17×17 enhancement | 2 | 0 | 0 | 0 / 0 |
| B31B 33×33 mixed-film diagnostic | 3 | 0 | 4.44e-16 | 0 / 0 |
| B31B 17×17 finite-rate absorber | 1 | 0 | 6.94e-18 | 0 / 0 |
| B31B 17×17 mixed film | 1 | 0 | 3.33e-16 | 0 / 0 |
| B31B 33×33 enhancement | 1 | 0 | 0 | 0 / 0 |
| B31B 33×33 finite-rate absorber | 1 | 0 | 5.55e-17 | 0 / 0 |
| NCCC 3C finite-rate film with liquid heat resistance | 1 | 0 | 0 | 0 / — |
| NCCC 3C species film with liquid heat resistance | 1 | 0 | 0 | 0 / — |

The independently stopped 3C and 17×17 solves returned identical primals.
In the 33×33 diagnostic the capture difference was zero, the largest
scaled primal difference was 7.44e-12 and the signed differences in
reboiler, condenser, trim and cross-HX duty were −2.70e-6, +2.63e-6,
+6.79e-7 and −6.68e-6 W per train. The achieved scaled residuals were
1.53e-10 on A and 1.59e-10 on B. Peak flooding fractions were 0.8123 in
the absorber and 0.9649 in the stripper under the diagnostic cap.

Controlled tests measured one → zero enthalpy requests for the full versus
state-only loading-path value. With five quadrature points, reusing the
bulk state removed one state evaluation and one state derivative and
kept all five tangents. The neutral-factor value and Jacobian used one
width-2 and one width-9 independent first-action batch plus all 18 mixed
actions. That is 20 calls versus 29 on A. The consumed-refusal and scalar
fallback checks passed. The two MDEA qualification fixtures retained the
loading-path enthalpy row and matched the native loading tangent chain
rule within 2.78e-16 on the qualification scales.

[Numerical summary](summary.json) · [Repository and integration checks](verification.txt).

## Basis and acceptance

- **NCCC 3C.** Fit A, 33 axial nodes and 96 film cells, twelve-state
  trapezoidal column with the resolved species film. The common start uses
  the accepted reduced-film arrays retained in the
  [pinned-wheel #21 replay](../issue21_38fba6d4_7case/README.md).
  The replay restores the seed envelope from the retained configuration,
  numerical record and solver metadata. It verifies the numerical record
  hash and matches the seed's source assets to the archived source tree
  before the column rechecks the normal seed and wheel admission.
- **B31B 17×17.** Paper 2 P0 fixed-preflight design, enhancement closure in
  both beds and the flashing branch, seeded from the accepted preflight.
- **B31B 33×33 film diagnostic.** P0, finite-rate absorber film and
  equilibrium-manifold stripper film, using the archived geometry, seed,
  flashing branch and flood cap of 1.0. Certification applies to that
  diagnostic cap. The Paper 2 commercial cap is 0.80.
  [Diagnostic basis](../../../../economic_optimization/results/runs/paper2_b31b_cost_opt/diagnosis/film_closed_33_relaxed.json).

A is column commit `bec1ca88f7af87866e7a500a88a73a6af1ddc12f`. Both
revisions use the immutable ePC-SAFT 0.1.2 wheel at Engine
`38fba6d496b64f932c3235359f86fc4ffa7393cf`, SHA-256
`9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`.
The Engine solved equilibrium with MA57. HSL, a collection of Fortran
codes for large-scale scientific computation. <https://www.hsl.rl.ac.uk/>

Each timed case starts a fresh process, with one untimed qualification per
revision and five serial, alternating A/B pairs. OpenMP, OpenBLAS, MKL and
NumExpr are capped at one thread. The launcher uses a 300 s end-to-end
deadline and supplies the same 300 s wall limit to IPOPT. The process timer
includes startup, assembly, initialization, solve, certification and writing.
The IPOPT subtotal is the main solver call on each workload. Native dispatch
totals count calls to `solved_state_actions`, `solved_state_first_actions`,
`pressure_actions`, and `pressure_first_actions`. Equilibrium solves
are reported separately. Timing includes the shared instrumentation on both
revisions. Load averages are retained at each launch.

Solve certification requires `Solve_Succeeded`, the existing conservation,
charge, bound and applicable hydraulic and branch checks, plus scaled KKT
residuals within 1e-6. B31B scaled primal feasibility is checked at 1e-7. Solve
deltas use each optimizer's independently returned primal. The 1e-12 gate
applies at **identical** primal vectors, including the common start and each
distinct timed return, via the supplied CasADi residual and `jac_g`. Duty
values are signed and divided by 1e8 W per train. A differing graph digest
retains sparse Jacobian and residual arrays for both evaluations.

## Reproduce

Use a checkout at the base above and run `bash scripts/setup_environment.sh`
in both checkouts. From the candidate checkout run the campaign with
`uv run --frozen python analyses/solver_cost/scripts/callback_throughput.py campaign BASE_CHECKOUT SCRATCH_RUN`.
Then run
`uv run --frozen python analyses/solver_cost/scripts/summarize_callback_throughput.py SCRATCH_RUN RETAINED_RUN`.
The case driver records the input and seed hashes, loaded wheel, dispatch
widths, times, primal iterates and certification. The summary requires a
zero process exit status before admitting any timed attempt or replay,
archives per-attempt `iterate.npz` and `result.json` payloads losslessly
in each workload's `payloads.tar.xz`, and reports paired raw differences
in capture, duties, design and profiles, with solver residuals and
fixed-iterate absolute differences. For compact tracked retention, all
nine workload folders and MDEA fixture outputs are bundled losslessly in
[workloads.tar.xz](workloads.tar.xz).

The first setup probe refused the original historical 3C seed's Engine
identity. The historical declaration names Engine `10b6a05` while this
study is pinned to `38fba6d4`. The #21 replay holds the same Fit A case and
transport inputs on the correct wheel. A subsequent commercial sweep probe
found an obsolete absolute path embedded in the #21 species request during
Engine verification. The commercial cases now verify the current pin through
the matching reduced request, which carries the same declarations and no
species seed path. These two setup refusals occurred before the affected NLP
was solved.

The shared Ryzen 9 5900XT host also ran the repository checks during the
early 3C pairs. The launch logs record the contemporaneous system load.
Timing ranges are used to judge whether the observed wall-time difference
rises above that variation. The native dispatch comparisons use fixed
requests per graph and report the equilibrium solve counts separately.

A launcher SIGTERM interrupted the original third mixed-film timing pair
after A had returned. B finished and wrote a passing certificate, while the
launcher was already gone and could not record its end-to-end time. The
campaign retained both results and reran that pair before measuring pairs
four and five. [Interrupted pair](interrupted_pair.tar.gz) ·
[Setup probes](setup_probes.tar.gz).
