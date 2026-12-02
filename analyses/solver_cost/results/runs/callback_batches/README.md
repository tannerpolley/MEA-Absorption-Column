# Bulk first-action batches and grouped species-film callbacks

[Issue #21](https://github.com/tannerpolley/MEA-Absorption-Column/issues/21) compares the twelve-state absorber on Fit A with 96 film cells, cosine-clustered trapezoidal axial nodes and a species-film rate multiplier of 0.5902. The matched timing comparison uses 3C at 33 nodes and the same retained reduced seed on both revisions. The fresh workflows generate the reduced seed from the feeds on the species grid, at 33 nodes for 1C–5C and 65 for 6C–7C. Each species workflow is compared with the retained species solution on its own grid.

## Numerical checks

The first iterate, residual, fused residual and sparse Jacobian match bit for bit at the 3C comparison point. Both revisions miss the pressure-state cache 3,234 times across the residual and fused Jacobian calls. Cache hits through the fused call fall from 43,428 to 14,322 because the candidate retrieves the pressure state once per film point for its first-action columns. The seed file hashes include the checked checkout path relocation. The initial iterate hash establishes identity after relocation. [Baseline probe](jacobian-before/residual_jacobian.json) and [candidate probe](jacobian-after/residual_jacobian.json).

The capture replay limit is 0.0001 percentage points. The liquid and vapor temperature limits at the retained tap positions are 0.01 K. The column and film use their existing numerical and physical acceptance checks. These are solution replays on common inputs.

## Measurement

The timer includes configuration resolution, the verified worker, initialization, IPOPT, certification and writing the attempt. Each solve has one numerical-library thread, a wall limit from its retained request and its own log. Launch and peak load, CPU and wall times, solver iterations, and verification outcomes are in [measurements.csv](measurements.csv). The shared AMD Ryzen 9 5900XT host was below a one-minute load of 8 at each launch. Peaks are reported even when they exceed 8, following the quick-wins launch rule. Up to three fresh-workflow lanes and one matched lane ran concurrently.

The baseline executable is `dc8d275cb10f219b5108df4818c15b0c9954e7ea`. The candidate executable is `dc5ecfbc231c3345ec65295183a80c66d6146cf0`. Engine 0.1.2 is `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`. All twenty column solves report MUMPS 5.4.1 for outer IPOPT. The species solves report MA57 for the Engine liquid equilibrium. The reduced seed records report outer IPOPT only. A representative liquid equilibrium on the same pin and environment returned MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

### Matched 3C timing

| Revision | Wall median and range (s) | CPU median and range (s) | Launch load range | Peak load range | IPOPT iterations |
|---|---:|---:|---:|---:|---:|
| Baseline | 123.0 [120.3, 163.3] | 120.8 [119.6, 128.0] | 4.82–7.91 | 7.92–17.47 | 5 |
| Batched | 106.1 [105.0, 130.3] | 105.5 [104.6, 111.7] | 7.67–<8.00 | 7.67–12.23 | 5 |

The three solves per revision reproduce the retained state matrix, capture and tap temperatures exactly. The wall median fell 13.8% and the CPU median fell 12.7%. The first pair encountered the highest load peaks. The second pair stayed below 8 throughout and went from 120.3 to 105.0 s wall and from 119.6 to 104.6 s CPU. Bulk liquid dispatch counts fell from 3,762 to 2,178, bulk vapor from 12,342 to 7,656 and film from 321,948 to 108,504. A dispatch can carry several first-action columns. [Matched medians and profile equality](summary.json).

### Feed-initialized workflows

| Case | Axial nodes | Seed wall (s) | Species wall (s) | Total CPU (s) | IPOPT iterations, seed / species |
|---|---:|---:|---:|---:|---:|
| 1C | 33 | 235.3 | 125.2 | 354.3 | 28 / 6 |
| 2C | 33 | 144.9 | 117.4 | 261.8 | 19 / 6 |
| 3C | 33 | 83.1 | 107.2 | 188.1 | 10 / 5 |
| 4C | 33 | 84.7 | 118.9 | 203.1 | 11 / 6 |
| 5C | 33 | 79.5 | 105.7 | 184.3 | 10 / 5 |
| 6C | 65 | 146.0 | 242.0 | 360.5 | 7 / 6 |
| 7C | 65 | 283.9 | 216.3 | 469.4 | 11 / 5 |

All seven species replays passed against their retained same-grid solutions. Capture and both phase tap temperatures agree at 0.01 pp and 0.01 K and differ by less than 10⁻⁸ pp and 10⁻⁸ K, respectively. The maximum scaled column residual is 3.6e-08 and the maximum scaled film conservation defect is 4.6e-09. The workflow wall times cover the two solves and exclude waiting for the launch-load gate. [Stage timing figure](timing.png).

## Verification

The focused pytest run passed all 112 tests, including bulk ordering and typed refusal, film point ordering and block sparsity, and the existing retained-profile handoff. The final Engine integration check passed on the pinned 0.1.2 wheel. [Check output and artifact audit](verification.txt).

## Engine pressure-action integration

Bulk batches use the pinned Engine's public `solved_state_first_actions` at each solved state. The film callback packs the interface, film cell centers and bulk point into one CasADi call per axial node. Its Jacobian has an independent block per point. `FilmPhase._pressure_first_actions` supplies the ordered active chart directions and the retained pressure-state anchor. It currently dispatches scalar `pressure_actions` requests. When an admitted wheel includes [Engine #395](https://github.com/tannerpolley/epcsaft/issues/395) at `b04974d0`, this method can call `Mixture.pressure_first_actions` on the ordered list and pass the results to the existing column assembly. Qualify scalar agreement and direction-specific availability on Fit A before adopting that wheel.

## Reproduction

Install the pinned environment in the candidate and the base checkout. Run from the repository root with a new result-directory label and a baseline checkout at `dc8d275c`. The runner retains the resolved requests, measurements and compressed numerical results.

```bash
root="$PWD"
out="$root/analyses/solver_cost/results/runs/callback_batches_replay"
runner="$root/analyses/solver_cost/scripts/callback_batches.py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

(cd "$base_checkout" && timeout 150s uv run --frozen python "$runner" jacobian "$out/jacobian-before")
timeout 150s uv run --frozen python "$runner" jacobian "$out/jacobian-after"

for repeat in 1 2 3; do
    (cd "$base_checkout" && uv run --frozen python "$runner" matched "$out/matched-before" --repeat "$repeat")
    uv run --frozen python "$runner" matched "$out/matched-after" --repeat "$repeat"
done
for case in 1C 2C 3C 4C 5C 6C 7C; do
    uv run --frozen python "$runner" fresh "$out/fresh-$case" --case "$case"
done
uv run --frozen python "$runner" report "$out"
uv run --frozen python analyses/solver_cost/scripts/plot_callback_batches.py "$out" "$out/timing.png"
```

These results await independent review and investigator promotion.
