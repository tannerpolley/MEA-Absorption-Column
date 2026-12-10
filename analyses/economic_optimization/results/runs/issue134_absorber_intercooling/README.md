# B31B absorber intercooling

At 90% capture, the same-model 33-node changes in capture cost span -0.0003 to +0.0031 USD/t. The comparison uses the lowest-cost certified stationary design found for each tested topology.

The 0.10 USD/t reporting resolution leaves the cost effect of either fixed split undecided for all three MEA models. Every optimized cooler reached the 0.001% draw floor on both meshes. The largest heat removal was 87.58 W per train in the second Baseline cooler, compared with reboiler duties above 50 MW per train. The optimized coolers therefore had negligible thermal effect. None of the six intercooled designs lowered reboiler duty at 17 nodes. The peak liquid temperatures at different bed counts also sample different axial meshes. Full-Range is the lowest-cost MEA model for all tested topologies on this common calculation basis.

The 313.15–353.15 K working interval is an Engine advisory. The second Baseline and Full-Range coolers returned at 305.4 K and 310.3 K, respectively, on the refined mesh. Both stages converged to the draw floor. All selected returns were inside the broader declared fit-range domain. The working-interval excursions are recorded in the stage results and establish neither low-temperature property validation nor appreciable operating cooling.
## Stationary designs at 17 nodes per bed

| MEA model | Topology | Capture cost (2018 USD/t) | Δ cost (USD/t) | Reboiler (GJ/t) | Peak liquid / vapor (K) | Absorber H × D (m) | Stripper H × D (m) | Scaled KKT | Energy (µW) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Adiabatic | 47.9163 | +0.0000 | 3.3985 | 332.31 / 330.97 | 8.00 × 13.61 | 12.38 × 5.36 | 1.3e-08 | +3.25 |
| Baseline | One cooler | 47.9279 | +0.0116 | 3.3996 | 331.51 / 330.98 | 8.00 × 13.61 | 12.32 × 5.36 | 4.4e-09 | +1.49 |
| Baseline | Two coolers | 47.9278 | +0.0115 | 3.3995 | 331.24 / 330.84 | 8.00 × 13.61 | 12.31 × 5.36 | 2.4e-10 | -11.65 |
| Full-Range | Adiabatic | 47.1956 | +0.0000 | 3.3419 | 332.50 / 331.18 | 8.00 × 13.49 | 11.19 × 5.27 | 1.3e-08 | -0.60 |
| Full-Range | One cooler | 47.2065 | +0.0109 | 3.3429 | 332.03 / 331.30 | 8.00 × 13.49 | 11.13 × 5.27 | 6.8e-08 | -1.94 |
| Full-Range | Two coolers | 47.2066 | +0.0110 | 3.3429 | 331.48 / 331.08 | 8.00 × 13.49 | 11.12 × 5.27 | 5.7e-08 | -17.76 |
| PAS′-SO | Adiabatic | 48.0677 | +0.0000 | 3.4229 | 332.25 / 331.06 | 8.00 × 13.56 | 16.02 × 5.29 | 1.8e-07 | -3.22 |
| PAS′-SO | One cooler | 48.0657 | -0.0020 | 3.4234 | 331.86 / 331.12 | 8.00 × 13.55 | 15.94 × 5.29 | 9.9e-09 | -5.81 |
| PAS′-SO | Two coolers | 48.0659 | -0.0018 | 3.4234 | 331.24 / 330.92 | 8.00 × 13.55 | 15.94 × 5.29 | 5.7e-08 | +3.84 |

| MEA model | Topology | Solvent MEA (kg/s) | Rich loading (mol/mol) | Cross-HX (m²) | Δ plant CW (m³/s) | Δ electricity (USD/t) | Active limits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Adiabatic | 79.084 | 0.51960 | 16451.3 | +0.00000 | +0.0000 | absorber height, kettle T, stripper bottom gas T, absorber flood, stripper flood |
| Baseline | One cooler | 79.242 | 0.51941 | 16515.7 | +0.00128 | +0.0006 | absorber height, IC draw 1 min, kettle T, stripper bottom gas T, absorber flood, stripper flood |
| Baseline | Two coolers | 79.253 | 0.51941 | 16522.1 | +0.00123 | +0.0007 | absorber height, IC draw 1 min, IC draw 2 min, kettle T, stripper bottom gas T, absorber flood, stripper flood |
| Full-Range | Adiabatic | 75.647 | 0.50650 | 16720.8 | +0.00000 | +0.0000 | absorber height, kettle T, stripper bottom gas T, absorber flood, stripper flood |
| Full-Range | One cooler | 75.792 | 0.50631 | 16779.6 | +0.00120 | +0.0005 | absorber height, IC draw 1 min, kettle T, stripper bottom gas T, absorber flood, stripper flood |
| Full-Range | Two coolers | 75.805 | 0.50631 | 16786.6 | +0.00118 | +0.0006 | absorber height, IC draw 1 min, IC draw 2 min, kettle T, stripper bottom gas T, absorber flood, stripper flood |
| PAS′-SO | Adiabatic | 73.183 | 0.50126 | 14626.2 | +0.00000 | +0.0000 | absorber height, kettle T, stripper bottom gas T, stripper flood |
| PAS′-SO | One cooler | 73.292 | 0.50114 | 14676.0 | +0.00084 | +0.0023 | absorber height, IC draw 1 min, kettle T, stripper bottom gas T, stripper flood |
| PAS′-SO | Two coolers | 73.296 | 0.50114 | 14678.5 | +0.00084 | +0.0024 | absorber height, IC draw 1 min, IC draw 2 min, kettle T, stripper bottom gas T, stripper flood |

The cooling-water column gives the change in total plant circulation, including the condenser and trim cooler. Solvent MEA flow and cross-HX area are per train. The CSV records the indexed active constraints and the full geometry.

## Intercooler sizing at 17 nodes per bed

Coolers are numbered top to bottom in the direction of liquid flow. Duties are signed, with cooling negative. Exchanger and pump TPC are per train in 2018 USD.

| MEA model | Topology / stage | Draw (%) | Inlet / return (K) | Duty (kW) | Area (m²) | Pump shaft / electric (kW) | Exchanger / pump TPC (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | One cooler / 1 | 0.001 | 316.968 / 316.965 | -2.8138e-05 | 1.5145e-06 | 0.0001897 / 0.0001997 | 0.0014328 / 879.28 |
| Baseline | Two coolers / 1 | 0.001 | 322.111 / 322.109 | -1.3206e-05 | 5.7354e-07 | 0.0001931 / 0.0002032 | 0.0005426 / 888.61 |
| Baseline | Two coolers / 2 | 0.001 | 314.312 / 305.429 | -0.087507 | 0.0067748 | 0.0001882 / 0.0001981 | 8.2454 / 873.66 |
| Full-Range | One cooler / 1 | 0.001 | 316.919 / 316.917 | -2.1142e-05 | 1.1405e-06 | 0.0001799 / 0.0001894 | 0.001079 / 851.73 |
| Full-Range | Two coolers / 1 | 0.001 | 321.996 / 321.994 | -1.2085e-05 | 5.2713e-07 | 0.0001834 / 0.0001931 | 0.00049868 / 861.68 |
| Full-Range | Two coolers / 2 | 0.001 | 314.319 / 310.364 | -0.037508 | 0.0025281 | 0.0001783 / 0.0001877 | 3.0769 / 845.72 |
| PAS′-SO | One cooler / 1 | 0.001 | 321.147 / 321.145 | -1.7511e-05 | 7.8899e-07 | 0.0001772 / 0.0001865 | 0.00074642 / 844.03 |
| PAS′-SO | Two coolers / 1 | 0.001 | 325.929 / 325.928 | -1.1958e-05 | 4.545e-07 | 0.0001809 / 0.0001904 | 0.00042998 / 854.63 |
| PAS′-SO | Two coolers / 2 | 0.001 | 316.892 / 316.880 | -0.00011402 | 6.16e-06 | 0.0001744 / 0.0001836 | 0.0074972 / 834.65 |

## Mesh and numerical verification

| MEA model | Adiabatic cost at 33 nodes (USD/t) | One cooler Δ cost at 17 / 33 (USD/t) | Two cooler Δ cost at 17 / 33 (USD/t) |
| --- | --- | --- | --- |
| Baseline | 47.9222 | +0.0116 / +0.0029 | +0.0115 / +0.0031 |
| Full-Range | 47.2012 | +0.0109 / +0.0027 | +0.0110 / +0.0030 |
| PAS′-SO | 48.0620 | -0.0020 / -0.0003 | -0.0018 / -0.0000 |

The largest change in a same-model paired cost difference on refinement is 0.0087 USD/t. The largest scaled primal violation is 4.3e-08. The largest scaled KKT defect is 1.8e-07. The largest absolute plant first-law defect is 17.76 µW. The plant gate is the smaller of 1 W and 10⁻⁴ of reboiler duty. Scaled primal and KKT limits are 10⁻⁷ and 10⁻⁶. The relative material and charge limits are 10⁻⁷.

All six zero-duty seed closures returned exactly zero cooler duty at a 50% draw. The temporary 1.0 flood cap admitted peaks up to 0.800063 in the absorber and 0.800391 in the stripper. The 1 K continuation removed 0.461–0.985 MW per train across the one- and two-cooler seeds. The canonical 0.80 cap was restored before freeing the controls. All 18 selected optimizations passed the independent flood checks and had full-row-rank equality Jacobians.

### Flash branch recovery

Three initial subcooled optimizations exceeded their wall budgets. The largest scaled defects were in stripper CO₂ film flux closure and measured 0.344 and 11.18 for two-stage Full-Range at 17 and 33 nodes, respectively, and 8.18 for one-stage PAS′-SO at 33 nodes. Full-Range recovered at both meshes after closing the zero-duty split from its own subcooled adiabatic profile, then refining the resulting subcooled optimum. A mesh-only retry for PAS′-SO still missed the CO₂ film row by 7.11. Its 33-node zero-duty recycle recovered the stripper rows to about 10⁻¹⁰. The remaining scaled water balance defect across the flash was 3.43 × 10⁻⁷ at frozen controls, so this endpoint remained a rejected seed. Freeing the design from that near-closed state resolved the defect and recovered the subcooled stationary branch. The archive preserves both recovery requests and original failures.

The three recovered subcooled endpoints cost 51.6792, 51.6808, and 51.5750 USD/t, respectively. Each reached incipience with certified plant and numerical checks. Their corresponding selected flashing designs have positive vapor fractions and distinct states, so the paired one-sided rule did not certify these incipient points. All selected designs are interior to the flashing branch. This study compares the best certified stationary solutions found for the fixed splits.

## Calculation basis

The four-train B31B.90 capture island receives 9,279.1 mol/s flue gas per train at 4.226 mol% CO₂. The inlet solvent is 30 wt% unloaded MEA and the absorber captures 90% of inlet CO₂. Both columns use the reference films. The basis retains the Paper 2 Stage 3 ISBL tariffs and bounds, including 0.80 maximum flooding and a 393.149 K kettle ceiling. Costs are 2018 USD per captured tonne on the condenser-vapor boundary. The analysis uses the pinned ePC-SAFT v0.2.2 wheel and the three adopted MEA bundles. Comparisons use fixed equal packed-bed splits and the best certified local solutions found. [B31B Exhibit A-5](https://www.netl.doe.gov/projects/files/NaturalGasCombinedCycleNGCCPowerPlantswithCarbonCaptureandExhaustGasRecycleEGR_101623.pdf#page=59) · [Paper 2 Stage 3 basis](../paper2_b31b_cost_opt/README.md) · [Issue #134 design and revision](https://github.com/tannerpolley/MEA-Absorption-Column/issues/134#issuecomment-7571849690)

The side draw returns at the local column pressure without changing apparent composition. The model mixes the return with the bypass on the native extensive liquid enthalpy basis. Each return has a 302.15 K lower bound and an inlet-to-return cooling-only constraint. Cooling water enters at 289.15 K and leaves at 300.15 K. The return bound preserves a 2 K margin above hot cooling water. Repeated elevations retain independent states on both sides of each cooler, with vapor enthalpy, pressure, and the four conserved component streams continuous. Hydraulic checks include both states at each interface and midpoints of positive-width packed cells.

The B&V Class 4 estimate uses 850 W/(m²·K) for the two heat exchangers and a 10% capacity margin on pump flow. The same-elevation circulation loop uses 55 kPa head, 75% shaft efficiency and 95% motor efficiency. The head combines the existing 25 kPa exchanger and 30 kPa line analogues. The thermal balance omits side-loop pump heat. Operating electrical demand and cooling water account for all four trains. [Pinned B&V exchanger and pump basis](https://github.com/tannerpolley/mea-flowsheet/blob/44744965bf1cf4d125ea3fb2131f20be08df88ce/flowsheets/MEA_NGCC_integrated_system_cost_module.py#L1051-L1149)

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Reproduction and records

Run the [serial campaign and readout scripts](../../../scripts/issue134_absorber_intercooling/) from the implementation commit in [provenance.json](provenance.json). Use the pinned Engine release and set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1`. Set `EPCSAFT_HSL_LIBRARY` to the local HSL installation for MA57. Each worker gets a finite wall deadline and an execution ID. Collection verifies the worker exit status and the worker's own Git and source stamps. The archive retains both flash branches, requests, returned primals and multipliers, worker logs, individual certificates, and selected results. The selected files retain any paired one-sided incipience certificate separately from raw worker output.

[summary.csv](summary.csv) gives selected designs and [attempt_summary.csv](attempt_summary.csv) records every attempt. The [lossless archive](attempts.tar.xz) retains the full profiles, physical and numerical residuals, ledgers, constraints, requests and source identities. The [verification record](verification.txt) reports repository gates and physical and numerical checks. The analysis authority lists this run as supporting evidence.
