# K4 species-film convergence diagnosis

The fixed-bulk projection reduced K4's scaled column residual from 4.83 × 10³ in the retained Issue 117 candidate to 2.06 × 10⁻⁷ on 17 nodes per bed. Mesh continuation reached 3.76 × 10⁻⁷ on 33 nodes per bed. Both best candidates passed film conservation, energy, cooler blending and bounds. The lean-inlet CO₂ film balance exceeded the required 10⁻⁷ column limit on both meshes, so K4 species-film capture, loading, duties, driving force and their mesh differences remain uncertified. [Attempt ledger](attempts.csv)

## Case and numerical basis

K4 is the 18 m, three-bed intercooled 2014 NCCC case in Akula et al. (2021), supplementary Tables S17–S18. The inlet solvent loading is 0.083 mol CO₂/mol MEA. The measured rich loading is 0.470 mol/mol, and the reported capture calculated from the gas and liquid measurements is 78.10% and 70.86%, respectively. Issue 117's accepted 33-node-per-bed reduced film gave 82.58% capture, 0.545 mol/mol rich loading and upper/lower cooler duties of 14.85/4.08 kW. [Issue 117 case and inputs](../issue117_wider_nccc/README.md)

The species calculations use the same inlet flows, cooler splits and return temperatures, thermodynamics and transport inputs as Issue 117. They use the original twelve-state conserved trapezoidal model with 96 cells through the film at each axial node, a film rate multiplier of 0.5902, and the source grid's film coordinates at each resolution. Cooler sides are distinct coincident axial nodes. The original checks require a scaled column residual ≤ 10⁻⁷, film conservation residual ≤ 10⁻⁶, absolute global energy defect ≤ 0.01 W, maximum cooler blend defect ≤ 10⁻⁵ K and every state within its original bounds. [Case file](../issue117_wider_nccc/attempts/K4/preflight/upper_2/case.json) · [Attempt ledger](attempts.csv)

## What blocked Issue 117

- The direct 17-node start had a scaled CO₂ continuity residual of 7.95 × 10⁵ at the lean inlet. After 60 iterations the largest residual was 4.83 × 10³ at 1.33 m in the bottom bed, where the film charge defect reached 0.181. The bottom heat flux equation was off by 24.6 kW/m². Cooler blend errors were 1.56 K and 15.32 K from bottom to top. The primal step fractions over the final ten iterations ranged from 0.014 to 0.747, and the final iterate followed one with a smaller residual of 3.79 × 10³. The large seed error started at the lean inlet and the rejected candidate had spread defects into the other beds and cooler conditions. [Retained 17-node attempt](../issue117_wider_nccc/attempts/K4/species_17/result/attempt.json.gz)
- The old 33-node attempts expired inside global collocation. The direct start logged seven nonfinite constraint trial evaluations and the top-13-projected start logged one. All eight affected the bottom bed, including six first-cell CO₂ balances. The historical stdout had IPOPT's banner with detailed iteration output disabled, so trial warnings locate rejected evaluations only. [Direct timeout](../issue117_wider_nccc/attempts/K4/species_33/result/attempt.json.gz) · [Top-projected timeout](../issue117_wider_nccc/attempts/K4/species_33_projected/result/attempt.json.gz)
- In the original 17-node run the constraint Jacobian used 1,062 of 1,288 IPOPT wall seconds. Film thermodynamic calls used 983 wall seconds across assembly and certification as well as the solver. The matched 33-node direct starts ran for three IPOPT steps with the same seed, thread count and equations. MA57 used 150.29 s and MUMPS used 150.27 s in IPOPT, with about 148 s on both runs spent in constraint and Jacobian evaluations. Both ended at a scaled residual near 2.06 × 10⁴, with the peak still at the lean inlet. The entire remaining MUMPS time was 2.17 s, including all linear solves and other IPOPT work. This one paired check bounds the possible direct factorization savings over the instrumented steps. It does not estimate the solver-to-solver difference over a complete run. [Solver traces](summary.json)

## Fixed-bulk projection and mesh continuation

For each of the 51 coarse axial nodes, the initializer held all seven bulk variables fixed and solved the local algebraic equations. It kept only finite corrections within the original state bounds that reduced the maximum scaled local residual. All 51 were adopted, including both sides of both intercoolers. The largest local seed residual fell from 7.95 × 10⁵ to 3.28 × 10⁻⁷ at the lean inlet. The initial global residual was 25.2 in the gas enthalpy balance at the top axial interval. It fell to 5.49 × 10⁻⁶ after three MA57 iterations and was then dominated by the detailed film. [Coarse projection](attempts/projected_17/projection.jsonl) · [Coarse IPOPT trace](attempts/projected_17/iterations.jsonl)

The 33-node continuation interpolated a coarse iterate with a scaled residual of 2.46 × 10⁻⁷ within each bed, preserving each side of each cooler. It then projected all 99 film states on the 33-node problem's frozen film coordinates before starting IPOPT on the original equations. The damped-correction probe started from a coarse snapshot at 2.06 × 10⁻⁷ and sampled sixteen fractions of the Newton direction at the lean node. None reduced the original maximum residual. [Fine projection](attempts/mesh_33/projection.jsonl) · [Fine IPOPT trace](attempts/mesh_33/iterations.jsonl) · [Damped-correction trial residuals](attempts/polished_17/projection.jsonl)

The 17-node projection returned at IPOPT's acceptable level after 14 iterations, with a scaled residual of 2.08 × 10⁻⁷. The damped-correction restart ended at its seven-iteration cap with a residual of 9.47 × 10⁻⁷. The 33-node attempt was interrupted at 606 s after iterates 7–10 retained the same maximum residual of 4.05 × 10⁻⁷ while the scaled state changes shrank to 1.03 × 10⁻¹³. It returned no completed candidate. The independently reevaluated snapshots below retain the best state reached on each mesh. [Summary](summary.json)

| Original check | Required | Best 17 nodes/bed | Best 33 nodes/bed |
| --- | ---: | ---: | ---: |
| Scaled column residual | ≤ 1 × 10⁻⁷ | 2.06 × 10⁻⁷ | 3.76 × 10⁻⁷ |
| Scaled film conservation | ≤ 1 × 10⁻⁶ | 6.64 × 10⁻⁹ | 6.65 × 10⁻⁹ |
| Absolute global energy defect (W) | ≤ 0.01 | 1.49 × 10⁻⁸ | 5.59 × 10⁻⁹ |
| Maximum cooler blend defect (K) | ≤ 1 × 10⁻⁵ | 0 | 5.68 × 10⁻¹⁴ |
| Original bounds | All states | Pass | Pass |

## Lean-inlet numerical obstruction

At the best probed coarse iterate, the seventh liquid-film cell at the 18 m lean inlet has a CO₂ balance defect of −4.06 × 10⁻¹⁵ mol m⁻² s⁻¹. The local CO₂ flux scale is only 1.97 × 10⁻⁸ mol m⁻² s⁻¹. The requested scaled limit therefore allows 1.97 × 10⁻¹⁵ mol m⁻² s⁻¹ in this row. The computed defect is 2.06 × 10⁻⁷ in scaled units, while the adjacent face fluxes are 1.62 × 10⁻³ and 1.58 × 10⁻³ mol m⁻² s⁻¹. The film conservation, global energy, cooler blend and original bounds checks pass at this snapshot. [Coarse certificate](coarse_certificate_probe.json)

The fixed-bulk algebraic Jacobian at the lean inlet has a 2-norm condition number of 1.80 × 10¹³ and a smallest singular value of 8.32 × 10⁻⁶ in the existing scales. Dividing by row and then column maxima reduces the condition number to 3.51 × 10⁶, with a smallest singular value of 1.10 × 10⁻⁶. At coarse IPOPT iteration 5, the recorded full equilibrated Newton step predicted a decrease from 3.61 × 10⁻⁷ to 6.20 × 10⁻⁹. The residual evaluation recorded during that probe gave 9.45 × 10⁻⁷. The trace and trial outputs survive, but later checkpoints superseded the iteration-5 state vector, so the retained files cannot reproduce that evaluation independently. At the retained best coarse snapshot, a symmetric perturbation of 10⁻¹⁵ in the seventh cell CO₂ log-ratio coordinate produced no change in the computed CO₂ balance, against a linear prediction of 1.16 × 10⁻⁸. At 10⁻¹⁴ the computed scaled change was 3.00 × 10⁻⁷, against a prediction of 1.27 × 10⁻⁷. The absolute linearization discrepancy is already larger than the column limit. The iteration-5 probe recorded a full-step discrepancy of 7.01 × 10⁻¹⁰ at the column bottom. This identifies the working-precision and scaling obstruction in the evaluated lean film, without establishing physical infeasibility or a global rank defect. [Near-root Newton comparison](near_root_probe.json) · [Lean and lower-bed perturbations](precision_probe.json)

On the fine mesh, the sixth-iteration snapshot repeated the obstruction at 18 m in the fifth liquid-film cell. Its CO₂ balance missed by 7.40 × 10⁻¹⁵ mol m⁻² s⁻¹ at the same scale of 1.97 × 10⁻⁸ mol m⁻² s⁻¹. The Newton model predicted that a full step would reduce the scaled node residual from 3.76 × 10⁻⁷ to 1.00 × 10⁻⁸. Direct reevaluation gave 1.13 × 10⁻⁶. The equilibrated Jacobian condition number was 3.51 × 10⁶. The snapshot passed film conservation at 6.65 × 10⁻⁹, global energy at 5.59 × 10⁻⁹ W, cooler blending at 5.68 × 10⁻¹⁴ K and the original bounds. [Fine certificate and Newton comparison](fine_certificate_probe.json)

The matched starts show that changing the sparse factorization provides little room to reduce the observed early cost. Consistent fixed-bulk starts reduce the number of costly full-column Jacobians. Further work to meet the strict limit needs a numerically better-resolved evaluation of lean-film transport and reaction defects at the same original scale.

![Fixed-bulk film projection by axial height and outer column residual by iteration](convergence.png)

## Reproduction

After repository setup, set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to 1 and expose the existing HSL library through `EPCSAFT_HSL_LIBRARY`. The replay uses fresh attempt labels and writes a new figure alongside the retained figure. Run the following from the repository root.

```bash
study=analyses/nccc_validation/results/runs/k4_species_diagnosis
replay=$(date -u +%Y%m%dT%H%M%SZ)
uv run --frozen python "$study/run.py" "${replay}_direct_33_ma57" --nodes 33 --direct --iterations 3 --wall 600
uv run --frozen python "$study/run.py" "${replay}_direct_33_mumps" --nodes 33 --direct --linear-solver mumps --iterations 3 --wall 600
uv run --frozen python "$study/run.py" "${replay}_projected_17"
uv run --frozen python "$study/run.py" "${replay}_mesh_33" --nodes 33 --from-iterate "${replay}_projected_17" --iterations 20 --wall 900
uv run --frozen python "$study/run.py" "${replay}_polished_17" --from-iterate "${replay}_projected_17" --polish --iterations 7 --wall 600
timeout 600 uv run --frozen python "$study/probe.py" "${replay}_projected_17" "$study/${replay}_probe.json" --node 50 --node 0 --node 33 --certificate
MPLBACKEND=Agg uv run --frozen python "$study/plot.py" "$study/${replay}_convergence.png" \
    --projected "${replay}_projected_17" --mesh "${replay}_mesh_33" --polished "${replay}_polished_17"
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```

The mesh and damped-correction attempts made during diagnosis used the best coarse snapshots available at their start, retained as `transferred_iterate.npz` in each corresponding attempt directory. For an exact seed replay, add `--seed-snapshot` with the corresponding saved file. Use `probe.py --snapshot` with the coarse or fine `best_iterate.npz` to diagnose a retained state directly. The iteration-5 probe is a record of the original evaluation only. To render the original trajectories, omit the three label options. Use `--attempts-dir` if the selected logs are elsewhere. The verified worker reads the Issue 117 reduced starts after lossless decompression into scratch. Each attempt retains its request, resolved configuration, solver trace, and worker result. The absolute wall limit covers preparation, projection, solve and certification. The solver-only timing excludes preparation and certification. The recorded fine run stopped at the demonstrated stall before its wall limit.

The pinned Engine final integration check passed. The full repository check passed with 511 tests and two warnings. [Engine identity and integration log](engine-integration.log)

Engine 0.1.2, commit `38fba6d496b64f932c3235359f86fc4ffa7393cf`, wheel SHA-256 `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
