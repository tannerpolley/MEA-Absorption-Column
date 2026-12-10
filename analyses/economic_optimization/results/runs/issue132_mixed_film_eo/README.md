# Commercial MEA mixed-film reoptimization

The NETL B31B case uses four trains, 30 wt% unloaded MEA and 90% dry CO₂ capture. The absorber uses the finite-rate film and the stripper uses the equilibrium manifold. Costs cover the Paper 2 ISBL capture island in 2018 USD. The flood cap is 0.80 in both beds, the kettle ceiling is 393.149 K, and the absorber and stripper Reynolds limits are 4.99 and 5.01 respectively. Hydraulic checks include the collocation nodes and midpoint audits.

## Certified designs

| Model | Film and mesh | Phase | Cost ($/t) | Duty (GJ/t) | Lean loading (mol/mol) | Kettle P (kPa) | HX ΔT (K) | Abs. H (m) | Abs. D (m) | Strip. H (m) | Strip. D (m) | HX area (m²) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | mixed 17 | flashing | 50.76 | 3.492 | 0.2627 | 189.55 | 4.63 | 9.85 | 13.88 | 18.18 | 5.51 | 19163.36 |
| Baseline | mixed 33 | flashing | 50.75 | 3.492 | 0.2629 | 189.59 | 4.63 | 9.83 | 13.88 | 18.10 | 5.51 | 19190.20 |
| Baseline | reference 17 | flashing | 47.92 | 3.398 | 0.2470 | 186.24 | 4.82 | 8.00 | 13.61 | 12.38 | 5.36 | 16451.38 |
| Baseline | reference 33 | flashing | 47.92 | 3.399 | 0.2472 | 186.29 | 4.82 | 8.00 | 13.61 | 12.31 | 5.36 | 16493.31 |
| Full-Range | mixed 17 | flashing | 49.89 | 3.448 | 0.2380 | 188.86 | 4.81 | 9.42 | 13.85 | 16.96 | 5.43 | 19584.99 |
| Full-Range | mixed 33 | flashing | 49.88 | 3.448 | 0.2381 | 188.89 | 4.81 | 9.40 | 13.85 | 16.88 | 5.43 | 19607.14 |
| Full-Range | reference 17 | flashing | 47.20 | 3.342 | 0.2215 | 185.18 | 5.03 | 8.00 | 13.49 | 11.19 | 5.27 | 16720.86 |
| Full-Range | reference 33 | flashing | 47.20 | 3.343 | 0.2217 | 185.22 | 5.02 | 8.00 | 13.49 | 11.13 | 5.27 | 16753.12 |
| PAS′-SO | mixed 17 | flashing | 50.62 | 3.433 | 0.2316 | 186.87 | 4.63 | 10.50 | 14.21 | 18.60 | 5.39 | 17760.66 |
| PAS′-SO | mixed 33 | flashing | 50.60 | 3.433 | 0.2318 | 186.90 | 4.63 | 10.47 | 14.21 | 18.52 | 5.39 | 17782.65 |
| PAS′-SO | reference 17 | flashing | 48.07 | 3.423 | 0.2067 | 182.15 | 4.97 | 8.00 | 13.56 | 16.02 | 5.29 | 14626.29 |
| PAS′-SO | reference 33 | flashing | 48.06 | 3.423 | 0.2069 | 182.19 | 4.97 | 8.00 | 13.55 | 15.93 | 5.29 | 14660.49 |

The exact attempts and same-mesh mixed-minus-reference and mesh deltas are in [summary.csv](summary.csv).

Baseline and Full-Range reference optima are the retained Paper 2 results. A fixed-design reference replay with the public Engine wheel checks numerical parity at the admission design. The PAS′-SO reference optima use the current release wheel on both meshes.

### Same-mesh film contrast

- **Baseline** · The absorber height is 9.85 m at 17 nodes and 9.83 m at 33 nodes. At 33 nodes the mixed-minus-reference differences are +2.82 USD/t in capture cost, +0.093 GJ/t in duty, +0.27 m in absorber diameter and +0.15 m in stripper diameter.
- **Full-Range** · The absorber height is 9.42 m at 17 nodes and 9.40 m at 33 nodes. At 33 nodes the mixed-minus-reference differences are +2.68 USD/t in capture cost, +0.105 GJ/t in duty, +0.36 m in absorber diameter and +0.16 m in stripper diameter.
- **PAS′-SO** · The absorber height is 10.50 m at 17 nodes and 10.47 m at 33 nodes. At 33 nodes the mixed-minus-reference differences are +2.54 USD/t in capture cost, +0.010 GJ/t in duty, +0.66 m in absorber diameter and +0.09 m in stripper diameter.

At 33 nodes the cost order is Full-Range < Baseline < PAS′-SO under the reference film and Full-Range < PAS′-SO < Baseline under the mixed film.

## Quadrature and admission

| Model | Δ capture fraction | Δ duty (GJ/t) | Δ cost ($/t) | 5 vs 9 | Admission |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.000000000 | 0.0003919 | 0.0027183 | Pass | admitted_canonical |
| Full-Range | 0.000000000 | 0.0000288 | 0.0001945 | Pass | admitted_canonical |
| PAS′-SO | 0.000000000 | 0.0003145 | 0.0021804 | Pass | admitted_canonical |

The campaign uses **5 quadrature points** and unanchored MEA diffusivities.

## Numerical and physical certificates

| Model | Mesh | Active mixed-film limits | Abs. height gap (m) | Abs. height bound multiplier ($/t/m) |
| --- | --- | --- | --- | --- |
| Baseline | 17 | kettle temperature upper, stripper bottom vapor temperature upper, stripper flooding fraction | 1.8505 | 0.000000 |
| Baseline | 33 | kettle temperature upper, stripper bottom vapor temperature upper, stripper flooding fraction | 1.8316 | 0.000000 |
| Full-Range | 17 | kettle temperature upper, stripper bottom vapor temperature upper, stripper flooding fraction | 1.4220 | 0.000000 |
| Full-Range | 33 | kettle temperature upper, stripper bottom vapor temperature upper, stripper flooding fraction | 1.4021 | 0.000000 |
| PAS′-SO | 17 | kettle temperature upper, stripper bottom vapor temperature upper, stripper flooding fraction | 2.4963 | 0.000000 |
| PAS′-SO | 33 | kettle temperature upper, stripper bottom vapor temperature upper, stripper flooding fraction | 2.4729 | 0.000000 |

| Model | Case | Equality rank | Scaled primal | Scaled KKT | Plant material | Plant charge | Plant energy (W) | Largest energy defect (W) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | mixed 17 | 439/439 | 1.50e-08 | 3.70e-09 | 1.53e-15 | 2.90e-14 | 7.99e-06 | 4.02e-04 |
| Baseline | reference 17 | 439/439 | 8.13e-08 | 5.82e-08 | 6.11e-16 | 2.93e-14 | 1.37e-06 | 1.36e-03 |
| Baseline | mixed 33 | 823/823 | 1.36e-08 | 2.38e-07 | 1.24e-15 | 2.82e-14 | 3.19e-06 | 5.05e-05 |
| Baseline | reference 33 | 823/823 | 6.93e-09 | 8.68e-09 | 2.17e-16 | 2.99e-14 | 2.15e-06 | 1.37e-04 |
| Full-Range | mixed 17 | 439/439 | 5.77e-08 | 1.44e-07 | 6.92e-16 | 2.14e-14 | 4.38e-06 | 1.11e-02 |
| Full-Range | reference 17 | 439/439 | 6.67e-08 | 6.30e-08 | 4.28e-15 | 3.64e-14 | 7.27e-06 | 6.92e-03 |
| Full-Range | mixed 33 | 823/823 | 3.43e-08 | 2.60e-08 | 2.30e-15 | 2.13e-14 | 5.48e-06 | 6.86e-04 |
| Full-Range | reference 33 | 823/823 | 1.25e-08 | 8.74e-09 | 3.45e-15 | 3.64e-14 | 9.95e-05 | 5.14e-04 |
| PAS′-SO | mixed 17 | 439/439 | 8.61e-08 | 1.28e-07 | 8.21e-16 | 2.71e-14 | 1.58e-06 | 1.31e-03 |
| PAS′-SO | reference 17 | 439/439 | 1.27e-08 | 3.16e-07 | 1.62e-15 | 2.78e-14 | 2.98e-08 | 2.65e-05 |
| PAS′-SO | mixed 33 | 823/823 | 1.84e-08 | 2.66e-08 | 2.53e-15 | 2.61e-14 | 1.91e-06 | 8.68e-05 |
| PAS′-SO | reference 33 | 823/823 | 9.97e-09 | 3.83e-08 | 8.10e-16 | 2.52e-14 | 9.24e-07 | 1.04e-03 |

| Model | Certified original starts | Certified after recovery | Cost spread ($/t) | Start agreement | 33 minus 17 ($/t) | Mesh cost agreement |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 3/3 | 3/3 | 0.00000 | Pass | -0.01074 | Pass |
| Full-Range | 3/3 | 3/3 | 0.00000 | Pass | -0.01080 | Pass |
| PAS′-SO | 2/3 | 3/3 | 0.00000 | Pass | -0.01418 | Pass |

Full node and midpoint hydraulic bounds, design-bound multipliers, cost ledgers and phase checks are retained with the attempts. Specific duty was independently recomputed from kettle duty and dry product flow, and cost was recomputed from the annual accounts and annual capture.

## Search and claim limits

The PAS′-SO high design was retried from its own cold seven-decision guess, using the enhancement-reference absorber only to prepare its initial state. The absorber interface was refreshed before optimizing the target mixed-film model. The commercial solve used the original decision set and constraint limits. Its certified cost was 50.615255 USD/t.

The archive preserves all 68 branch attempts across 28 cases. Of these, 30 lack certification. [attempt_summary.csv](attempt_summary.csv) gives each attempt's status, exact continuation source and failure signature. A failed branch leaves the corresponding search outcome open unless its numerical evidence establishes a limiting mechanism.

- Branch_Wall_Deadline · 3
- Infeasible_Problem_Detected · 2
- Maximum_WallTime_Exceeded · 1
- Solve_Succeeded · 12
- ValueError · 12

- PAS′-SO, mixed stage3 start high, flashing reached the 600 s wall deadline. Returned checkpoints recorded Infeasible_Problem_Detected with scaled residual 0.00678, Solve_Succeeded with scaled residual 6.27e-11, Solve_Succeeded with scaled residual 6.44e-08. The branch outcome remains unresolved.
- PAS′-SO, mixed stage3 start high, subcooled reached the 600 s wall deadline. Returned checkpoints recorded Infeasible_Problem_Detected with scaled residual 0.00678, Solve_Succeeded with scaled residual 6.27e-11, Solve_Succeeded with scaled residual 6.44e-08. The branch outcome remains unresolved.
- Full-Range, mixed stage3 start high, subcooled reached the 600 s wall deadline. Returned checkpoints recorded Solve_Succeeded with scaled residual 1.35e-11, Solve_Succeeded with scaled residual 7.37e-08, Infeasible_Problem_Detected with scaled residual 0.0273. The branch outcome remains unresolved.

The Full-Range fixed-design flashing attempt put stripper node 13 vapor water at its 0.001 mol/s lower bound. The largest scaled residual was 0.06875 in the adjoining stripper water balance. The plant water and CO₂ defects were 7.89% and 2.81%. Peak floods of 0.735 and 0.651 ruled out a saturated flood cap at that returned point.
The wet Baseline mixed-film seed certified the same Full-Range problem at the 0.80 cap. Stripper vapor water stayed above 532.8 mol/s, and the scaled residual dropped to 4.95e-11. This identifies a start-dependent dry solution while preserving the original attempt.

These are stationary designs for the specified B31B model and economic boundary. The contrast changes both films together. The Engine working-range advisories apply to these modeled states. The certifying KKT checks and the independent starts bound the search evidence to the tested starts and phases. The provenance records the PAS′-SO bulk states and loading-path bounds at each certified design for comparison with the bundle's qualification envelope.

The first interface seeds refused the signed endpoint because $G-Dm$ was nonpositive. At the Baseline absorber bottom, the zero-jump defect was −0.0001065 mol/(m² s) and the defect at 0.125 was +0.03574 mol/(m² s). The initializer found the signed root within the same interval while preserving the kinetic domain check. The refusals and the probe are retained.

Component and derivative evaluations of the reactive state dominate the computational work. Only branch winners or eligible phase-local precursors are refined to 33 nodes. The campaign uses one thread per branch, reuses the same solved physical basis at refinement and limits each attempt to 600 s or 900 s from initialization through certification.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

See [provenance.json](provenance.json) for the release wheel and input identities and [verification.txt](verification.txt) for the repository checks.
