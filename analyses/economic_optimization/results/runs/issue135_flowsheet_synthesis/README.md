# B31B rich-solvent split and lean vapor compression

12 of 12 core cases met the mesh-33 single-branch or paired-branch certification gates.
Costs are 2018 USD per captured tonne at 90% absorber capture. Each delta uses the Standard case for the same MEA model and mesh.
Vapor compressor shaft power and column dimensions are per train.

LVC lowered steam duty by 0.068–0.078 GJ/t across the three MEA models. The certified cost rose by $0.035–$0.085/t. RSS alone changed cost by less than $0.001/t. The combined PAS′-SO design used a 0.61% bypass and changed cost by less than $0.001/t relative to LVC alone.

| MEA model | Configuration | Cost ($/t) | Δ cost ($/t) | Steam (GJ/t) | LVC shaft (MW) | Flash (kPa) | RSS (%) | Absorber H × D (m) | Stripper H × D (m) | KKT | Plant energy defect (W) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Baseline | Standard | 47.92 | +0.00 | 3.399 | 0.00000 | — | 0.00 | 8.00 × 13.61 | 12.31 × 5.36 | 8.7e-09 | 3.4e-06 |
| Baseline | RSS | 47.92 | +0.00 | 3.399 | 0.00000 | — | 0.00 | 8.00 × 13.61 | 12.31 × 5.36 | 1.9e-10 | -3.2e-06 |
| Baseline | LVC | 47.96 | +0.04 | 3.321 | 0.01338 | 171.15 | 0.00 | 8.00 × 13.58 | 13.20 × 5.37 | 2.2e-10 | 4.1e-06 |
| Baseline | RSS + LVC | 47.96 | +0.04 | 3.321 | 0.01338 | 171.15 | 0.00 | 8.00 × 13.58 | 13.20 × 5.37 | 1.9e-10 | 4.8e-06 |
| Full-Range | Standard | 47.20 | +0.00 | 3.343 | 0.00000 | — | 0.00 | 8.00 × 13.49 | 11.13 × 5.27 | 8.7e-09 | 7.1e-06 |
| Full-Range | RSS | 47.20 | +0.00 | 3.343 | 0.00000 | — | 0.00 | 8.00 × 13.49 | 11.13 × 5.27 | 2.4e-11 | 3.3e-06 |
| Full-Range | LVC | 47.29 | +0.08 | 3.274 | 0.01262 | 170.03 | 0.00 | 8.00 × 13.46 | 12.09 × 5.28 | 9.6e-10 | -2.2e-06 |
| Full-Range | RSS + LVC | 47.29 | +0.08 | 3.274 | 0.01262 | 170.03 | 0.00 | 8.00 × 13.46 | 12.09 × 5.28 | 7.9e-08 | -3.4e-06 |
| PAS′-SO | Standard | 48.06 | +0.00 | 3.423 | 0.00000 | — | 0.00 | 8.00 × 13.55 | 15.93 × 5.29 | 1.8e-08 | -9.4e-06 |
| PAS′-SO | RSS | 48.06 | +0.00 | 3.423 | 0.00000 | — | 0.21 | 8.00 × 13.55 | 15.93 × 5.29 | 1.0e-07 | 6.1e-06 |
| PAS′-SO | LVC | 48.10 | +0.04 | 3.348 | 0.01290 | 167.71 | 0.00 | 8.00 × 13.47 | 16.71 × 5.31 | 5.2e-08 | -2.8e-06 |
| PAS′-SO | RSS + LVC | 48.10 | +0.03 | 3.348 | 0.01290 | 167.69 | 0.61 | 8.00 × 13.46 | 16.73 × 5.31 | 3.3e-08 | 1.3e-06 |

## Mesh, starts and interaction

The mesh check compares each alternative’s paired cost delta at 17 and 33 nodes per bed. The target is 0.10 USD/t.
The independent-start check uses the spread of certified 17-node points at a 0.05 USD/t target.

| MEA model | Alternative | Δ cost, 17 ($/t) | Δ cost, 33 ($/t) | Mesh change ($/t) | Certified start spread ($/t) |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | RSS | -5.5e-10 | 1.0e-09 | 1.6e-09 | 1.1e-09 |
| Baseline | LVC | 0.041 | 0.041 | 3.2e-04 | 1.1e-08 |
| Baseline | RSS + LVC | 0.041 | 0.041 | 3.2e-04 | 8.7e-10 |
| Full-Range | RSS | 1.4e-09 | 1.4e-09 | 2.8e-11 | 2.5e-10 |
| Full-Range | LVC | 0.084 | 0.085 | 2.8e-04 | 5.0e-10 |
| Full-Range | RSS + LVC | 0.084 | 0.085 | 2.8e-04 | 6.1e-10 |
| PAS′-SO | RSS | 2.2e-09 | -9.9e-05 | 9.9e-05 | 1.8e-09 |
| PAS′-SO | LVC | 0.035 | 0.036 | 2.8e-04 | 1.9e-09 |
| PAS′-SO | RSS + LVC | 0.035 | 0.035 | 2.5e-04 | 8.5e-10 |

The cost interaction is the combined cost minus each single-alternative cost plus the Standard cost.
- Baseline interaction is less than 0.000001 USD/t in magnitude at 33 nodes.
- Full-Range interaction is less than 0.000001 USD/t in magnitude at 33 nodes.
- PAS′-SO interaction is -0.0007 USD/t at 33 nodes.

## Cooling and equipment

| MEA model | Configuration | CW duty, plant (MW) | Cross-HX area (m²) | Reboiler area (m²) | Condenser area (m²) | LVC motor (MW, plant) | Lean booster motor (MW, plant) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Standard | 90.46 | 16493.3 | 1489.8 | 1175.5 | — | — |
| Baseline | RSS | 90.46 | 16493.3 | 1489.8 | 1175.5 | — | — |
| Baseline | LVC | 85.62 | 15793.4 | 1444.4 | 1117.3 | 0.05634 | 0.01911 |
| Baseline | RSS + LVC | 85.62 | 15793.4 | 1444.4 | 1117.3 | 0.05634 | 0.01911 |
| Full-Range | Standard | 81.68 | 16753.1 | 1465.0 | 1090.5 | — | — |
| Full-Range | RSS | 81.68 | 16753.1 | 1465.0 | 1090.5 | — | — |
| Full-Range | LVC | 77.45 | 15999.2 | 1424.6 | 1039.7 | 0.05313 | 0.01793 |
| Full-Range | RSS + LVC | 77.45 | 15999.1 | 1424.6 | 1039.7 | 0.05313 | 0.01793 |
| PAS′-SO | Standard | 87.64 | 14660.4 | 1500.2 | 1137.7 | — | — |
| PAS′-SO | RSS | 87.65 | 14641.6 | 1500.2 | 1134.3 | — | — |
| PAS′-SO | LVC | 82.97 | 14283.2 | 1456.6 | 1082.6 | 0.05433 | 0.01735 |
| PAS′-SO | RSS + LVC | 82.99 | 14231.0 | 1456.7 | 1072.8 | 0.05432 | 0.01734 |

### Active constraints

- Baseline, Standard — absorber flooding cap, absorber minimum height, kettle maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Baseline, RSS — RSS minimum bypass, absorber flooding cap, absorber minimum height, kettle maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Baseline, LVC — LVC discharge maximum temperature, absorber flooding cap, absorber minimum height, mixed vapor maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Baseline, RSS + LVC — LVC discharge maximum temperature, RSS minimum bypass, absorber flooding cap, absorber minimum height, mixed vapor maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Full-Range, Standard — absorber flooding cap, absorber minimum height, kettle maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Full-Range, RSS — RSS minimum bypass, absorber flooding cap, absorber minimum height, kettle maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Full-Range, LVC — LVC discharge maximum temperature, absorber flooding cap, absorber minimum height, mixed vapor maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- Full-Range, RSS + LVC — LVC discharge maximum temperature, RSS minimum bypass, absorber flooding cap, absorber minimum height, mixed vapor maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- PAS′-SO, Standard — absorber minimum height, kettle maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- PAS′-SO, RSS — absorber minimum height, kettle maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- PAS′-SO, LVC — LVC discharge maximum temperature, absorber minimum height, mixed vapor maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.
- PAS′-SO, RSS + LVC — LVC discharge maximum temperature, absorber minimum height, mixed vapor maximum temperature, packed stripper bottom vapor maximum temperature, stripper flooding cap.

### Matched absorber intercooling

- Baseline with one equal-height split intercooler — 47.925 USD/t for Standard and 47.966 USD/t for RSS + LVC (+0.041 USD/t).
- Full-Range with one equal-height split intercooler — 47.204 USD/t for Standard and 47.289 USD/t for RSS + LVC (+0.085 USD/t).
- PAS′-SO with one equal-height split intercooler — 48.062 USD/t for Standard and 48.097 USD/t for RSS + LVC (+0.035 USD/t).

### Installed-cost sensitivity

All repriced costs and break-even thresholds below apply at each design’s certified geometry and controls (reoptimized 0.5× and 2.0× compressor-cost cases in `summary.csv` preserved the same cost ordering against their no-LVC references).

- Baseline LVC at the certified geometry and controls costs 47.935 USD/t at half the compressor installed anchor and 48.020 USD/t at twice the anchor. Break-even installed compressor cost is 50,584 USD per train.
- Baseline RSS + LVC at the certified geometry and controls costs 47.935 USD/t at half the compressor installed anchor and 48.020 USD/t at twice the anchor. Break-even installed compressor cost is 50,584 USD per train.
- Full-Range LVC at the certified geometry and controls costs 47.258 USD/t at half the compressor installed anchor and 47.341 USD/t at twice the anchor. It has no positive break-even installed compressor cost at fixed geometry and controls: setting installed compressor capital to zero still leaves it at 47.231 USD/t (+0.029 USD/t above Standard).
- Full-Range RSS + LVC at the certified geometry and controls costs 47.258 USD/t at half the compressor installed anchor and 47.341 USD/t at twice the anchor. It has no positive break-even installed compressor cost at fixed geometry and controls: setting installed compressor capital to zero still leaves it at 47.231 USD/t (+0.029 USD/t above RSS).
- PAS′-SO LVC at the certified geometry and controls costs 48.070 USD/t at half the compressor installed anchor and 48.154 USD/t at twice the anchor. Break-even installed compressor cost is 63,592 USD per train.
- PAS′-SO RSS + LVC at the certified geometry and controls costs 48.069 USD/t at half the compressor installed anchor and 48.153 USD/t at twice the anchor. Break-even installed compressor cost is 65,844 USD per train.

## Basis and numerical evidence

The four-train B31B.90 capture island receives 9,279.1 mol/s flue gas per train at 4.226 mol% inlet CO₂. Every comparison uses 30 wt% unloaded MEA, reference films, the 0.80 flooding cap, and Stage 3 ISBL tariffs from blower suction to condenser vapor. RSS is a cold top-mixed bypass with a zero incremental split-hardware allowance. LVC uses adiabatic pressure letdown, a single-stage 0.80-isentropic-efficiency vapor compressor, a flooded-suction liquid pressure-recovery pump, and 0.95 motor efficiencies. Direct NLP bounds keep the flash at 100–219 kPa and 330–393.149 K, both discharge temperatures at 330–399.5 K, and the packed bottom mixed vapor at or below 393.149 K. The installed drum and compressor proxies extrapolate to small duties. Equipment selection would require vapor compressor maps, turndown, wet-vapor materials, entrainment and pump suction checks. [Paper 2 Stage 3 basis](../paper2_b31b_cost_opt/README.md) · [Issue #135 design](https://github.com/tannerpolley/MEA-Absorption-Column/issues/135#issuecomment-7572098748) · [Design Revision 1](https://github.com/tannerpolley/MEA-Absorption-Column/issues/135#issuecomment-7572198665)

Candidate selection requires full equality-Jacobian rank, scaled primal defect ≤ 10⁻⁷, scaled stationarity, complementarity and dual-sign defects ≤ 10⁻⁶, relative material and charge defects ≤ 10⁻⁷, and plant energy error ≤ min(1 W, 10⁻⁴ × reboiler duty). The native phase checks include adiabatic liquid-only flash inversion, both HX paths, positive LVC phase flows and finite condensation trial evidence at the vapor ports. These checks support the best certified local stationary points found on the sampled branches and meshes.

The campaign recorded 118 isolated attempts and 0 paired incipient certificates. There are 64 accepted attempts and 54 rejected or uncollected attempts. The attempt CSV gives the reason and solved values wherever returned. Raw requests, worker results, checkpoints and logs remain in the archive with the separate paired-certificate records. [Selected cases](summary.csv) · [Attempt table](attempt_summary.csv) · [Archive](attempts.tar.xz) · [Provenance and mesh checks](provenance.json) · [Verification](verification.txt)

The campaign uses the pinned ePC-SAFT v0.2.2 wheel and the serial thread settings recorded in provenance. The Full-Range combined-plus-intercooler subcooled start reached its IPOPT wall limit with a 0.00143 scaled primal defect led by the near-top stripper CO₂ flux equation and a 0.0672 stationarity defect. The branch-aligned 33-node restart reached the subcooled incipient point in 137 s at 50.179 USD/t, 2.890 USD/t above the certified flashing design. It still requires a matching flashing-side KKT certificate. The original attempt, row diagnosis and restart are retained. A Baseline sensitivity controller interruption returned exit 143 and left no worker result. Its rerun completed under the same source stamp.

Native packed-column and phase-property callbacks dominate solve time. Matched branch starts at 17 nodes warm the 33-node comparison. The alternate LVC start uses the admitted 1 kPa flash state directly. The continuation start uses the admitted 5 kPa state.

Reproduce the campaign with OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to 1 and EPCSAFT_HSL_LIBRARY set to the installed HSL library by running the campaign driver through the repository’s pinned uv environment; the summarizer reads the completed scratch campaign. The retained archive was produced from implementation commit `ea3f8d5c` (where the six `lvc_17_independent` 1 kPa starts and the Full-Range `rss_lvc_ic1_33_branch_aligned` subcooled restart were run under the same worker/driver stamp); the updated driver on this branch executes both the 1 kPa and 5 kPa LVC starts and the branch-aligned subcooled retry automatically in one run. [Campaign driver](../../../scripts/issue135_flowsheet_synthesis/run.py) · [Summarizer](../../../scripts/issue135_flowsheet_synthesis/summarize.py)

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
