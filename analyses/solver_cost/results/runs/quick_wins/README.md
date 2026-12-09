# Species-film workflow cost

[Issue #21](https://github.com/tannerpolley/MEA-Absorption-Column/issues/21) compares exact pressure-state reuse, retained-profile admission after an iteration-budget change, and a feed-initialized reduced seed. The inputs are the retained Fit A requests at 96 film cells, cosine-clustered trapezoidal nodes and a film rate multiplier of 0.5902. The cache comparison uses 3C at 65 nodes. The seed comparisons use 7C at 33 nodes.

[Measurements](measurements.csv) retain the launch and peak load, CPU and wall time, IPOPT iteration count, capture difference, temperature difference at the retained tap positions, and conservation checks. [Summary](summary.json) gives the underlying times and medians. The capture replay limit is 0.0001 percentage points. Capture and both phase temperatures are also compared after rounding to 0.01 pp and 0.01 K, respectively. The column and film keep their original acceptance checks. These are numerical comparisons on common inputs.

The wall timer includes configuration resolution, the verified column worker, initialization, IPOPT, certification and writing the attempt. In the two-stage runs, workflow time sums the reduced and species wall times. Each stage starts with a fresh worker and one thread per numerical library. Each recorded timing started below a one-minute load of 8 on the Ryzen 9 5900XT. The earliest timed attempt at each repetition enters the summary. Attempts with higher load after launch remain visible alongside their CPU times. The strict load rule from the original study is recorded in the `load_accepted` column. Busy waits without a solve and the checkout-path refusal are retained outside the timing medians.

The base executable is `f0de830d06581e1f6e05fe8b64aaf409ee6746f9`. The Engine is `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`. The outer IPOPT uses MUMPS. The Engine uses MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Pressure-state reuse

The 65-node mesh needs 6,370 cache entries for 96 cell centers, the interface and the bulk at each node. At the same initial iterate, the old cache incurred 6,370 misses in the residual and 12,740 more in the fused residual/Jacobian call. The mesh-sized cache incurred 6,370 in the residual and zero additional misses in the fused call. The iterate, residual, fused residual and sparse Jacobian hashes match across revisions. [Original cache](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/quick_wins/jacobian-before/residual_jacobian.json) and [mesh-sized cache](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/quick_wins/jacobian-after/residual_jacobian.json).

In full solves, total pressure-state misses fell from 140,140 to 38,220. The state matrix, capture, temperatures and IPOPT iteration count match exactly. The largest scaled column residual is 2.09 × 10⁻⁸ and the largest scaled film conservation defect is 2.96 × 10⁻⁹, within the existing 10⁻⁷ and 10⁻⁶ bounds. This change saves repeated pressure-state construction. The Engine's directional pressure actions still run when the Jacobian requests them.

The wall median fell from 254.8 s [247.9, 259.2] to 229.6 s [227.6, 231.5], a 9.9% reduction with three repeats per side. The CPU median fell from 254.3 to 228.7 s. Peak child RSS across those repeats rose from 794 to 802 MiB.

## Reduced seed

The original code refused the accepted 7C 65-node seed with a 20-iteration budget when the 33-node request allowed 60 iterations. It reported an identity mismatch before IPOPT in all three attempts, after 2.12 s at the median. The patched code admits the budget change and produces the exact retained 33-node reduced profile in three IPOPT iterations. The median wall time was 38.0 s [37.2, 39.0], compared with 37.5 s [36.7, 40.1] for a seed with a matching budget. The timing difference lies within the observed ranges. The change allows reuse of the accepted seed on retry.

The feed-initialized 33-node reduced solve uses the same public configuration with empty `initialization.values`. It takes 11 IPOPT iterations. The normal reduced-to-species handoff consumes the accepted reduced output at the target mesh. The resulting species capture is 73.64%, and the capture and both phases' tap temperatures reproduce the retained results to within 10⁻⁸ pp and 10⁻⁸ K. The maximum scaled column residual is 2.13 × 10⁻⁸ and the maximum scaled film conservation defect is 1.88 × 10⁻⁹. The repeated comparison covers 7C on the 33-node benchmark only.

The feed-initialized workflow took 251.5 s [248.7, 253.5]. With an accepted 65-node profile already available, interpolating and correcting it on the target mesh took 159.0 s [153.6, 163.3] through the species solve. Each median uses three repeats. The archived full seed chain and species solve account for 1,060.2 s in one retained record, including 870.0 s for predecessor reduced solves. Starting from the feeds avoids that chain. Reusing an already available profile remains faster. [Seven-case timing and seed ancestry](../../../../species_film/results/runs/seven_case/cost.csv).

## Axial mesh

The retained 33-to-65-node refinements at 96 film cells give the following changes. The maximum tap change covers both phases. [Refinement values](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/seven_case/axial_refinement.csv) and [capture values](../../../../species_film/results/runs/seven_case/capture.csv).

| Case | Capture change, pp | Printed capture at 33 → 65 nodes, % | Max tap change, K |
|---|---:|---:|---:|
| 1C | −0.00428 | 97.77 → 97.77 | 0.0364 |
| 2C | −0.00152 | 93.84 → 93.84 | 0.0265 |
| 3C | +0.00487 | 88.49 → 88.49 | 0.0191 |
| 4C | +0.00359 | 89.57 → 89.58 | 0.0193 |
| 5C | +0.000004 | 90.65 → 90.65 | 0.0244 |
| 6C | +0.01041 | 72.66 → 72.67 | 0.0127 |
| 7C | +0.02208 | 73.64 → 73.66 | 0.0134 |

For a case-specific configuration governed by an absolute 0.01 pp capture limit, use 33 nodes for 1C–5C and 65 for 6C–7C. For exact agreement of printed capture, keep 4C at 65 as well. Keep 65 in all seven cases when the deliverable requires 0.01 K temperature agreement with the retained 65-node results. The 65-to-129-node checks on 6C and 7C change capture by 0.0026 and 0.0057 pp and all taps by at most 0.004 K. The retained benchmark wall medians at 33 and 65 nodes were 117.4 and 255.3 s for 3C and 121.0 and 279.9 s for 7C. The code commits leave axial-mesh selection to the request.

## Reproduction

Run from the repository root with a new result-directory label. `base_checkout` is a checkout of the base executable with the pinned environment installed. The scripts write each request, measurement and exact compressed numerical record. A legacy seed for the cache comparison requires a checkout-relative path translation. The script checks that the translated dependencies and all input hashes match the resolved request before use. The original-path refusal is in [the preflight record](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/solver_cost/issue127-pre-cleanup/analyses/solver_cost/results/runs/quick_wins/cache/preflight_original_path.json).

```bash
root="$PWD"
label=quick_wins_replay
out="$root/analyses/solver_cost/results/runs/$label"
runner="$root/analyses/solver_cost/scripts/quick_wins.py"

agent-heavy uv run --frozen python "$runner" cache "$out/cache"
(cd "$base_checkout" && agent-heavy uv run --frozen python "$runner" cache "$out/cache-before")

agent-heavy uv run --frozen python "$runner" budget-source "$out/budget-source"
seed="$root/.tmp_local/issue21/$label/budget-source/7C-65-1-reduced-1/column/attempt.json"
(cd "$base_checkout" && agent-heavy uv run --frozen python "$runner" budget-retry "$out/budget-before" --budget-seed "$seed" --reject-budget-seed)
agent-heavy uv run --frozen python "$runner" budget-retry "$out/budget-after" --budget-seed "$seed"

agent-heavy uv run --frozen python "$runner" budget-control "$out/budget-control"
agent-heavy uv run --frozen python "$runner" fresh "$out/fresh"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
(cd "$base_checkout" && timeout 150s uv run --frozen python "$runner" jacobian "$out/jacobian-before")
timeout 150s uv run --frozen python "$runner" jacobian "$out/jacobian-after"
uv run --frozen python analyses/solver_cost/scripts/summarize_quick_wins.py "$out"
```

The two Jacobian runs replay IPOPT's residual and fused residual/Jacobian at the same initial iterate. They clear the pressure-state cache before the residual call and record its statistics after each call. The SHA-256 values cover the sparse row and column indices and the exact floating-point values.

`uv run --frozen pytest -q -p no:cacheprovider --tb=short --disable-warnings --no-header` passed all 350 tests. The final Engine integration check passed. These results await independent review and investigator promotion.
