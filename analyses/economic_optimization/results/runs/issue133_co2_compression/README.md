# B31B pressure-coupled CO₂ compression

Adding the solved compression train raises cost by **11.12–11.18 USD per captured tonne** at 90% capture. Full-Range gives the lowest total, 58.33 USD/t at 17 nodes and 58.34 USD/t at 33 nodes. At 17 nodes the coupled designs increase kettle pressure by 0.75–1.65 kPa and shorten the packed stripper by 1.01–1.27 m. Reoptimizing the capture design for the coupled objective saves 0.005–0.010 USD/t at that mesh.

The pressure pairs below give kettle and stripper-top absolute pressures. The second value is the available compressor suction pressure on the capture-only basis. The coupled capture-cost column evaluates capture equipment and utilities at the coupled design.

## Stationary designs at 17 × 17 nodes

| MEA model | Boundary | Kettle / suction (kPa) | Lean loading | HX approach (K) | Absorber H × D (m) | Stripper H × D (m) | Reboiler (GJ/t) | Capture cost (USD/t) | Total (USD/t) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | Capture only | 186.24 / 185.70 | 0.2470 | 4.82 | 8.00 × 13.61 | 12.38 × 5.36 | 3.3985 | 47.92 | — |
| Baseline | Coupled | 187.40 / 186.92 | 0.2529 | 4.71 | 8.00 × 13.64 | 11.31 × 5.38 | 3.3957 | 47.92 | 59.04 |
| Full-Range | Capture only | 185.18 / 184.68 | 0.2215 | 5.03 | 8.00 × 13.49 | 11.19 × 5.27 | 3.3419 | 47.20 | — |
| Full-Range | Coupled | 186.83 / 186.40 | 0.2294 | 4.91 | 8.00 × 13.53 | 9.92 × 5.29 | 3.3383 | 47.21 | 58.33 |
| PAS′-SO | Capture only | 182.15 / 181.40 | 0.2067 | 4.97 | 8.00 × 13.56 | 16.02 × 5.29 | 3.4229 | 48.07 | — |
| PAS′-SO | Coupled | 182.90 / 182.21 | 0.2112 | 4.87 | 8.00 × 13.63 | 15.01 × 5.30 | 3.4214 | 48.07 | 59.25 |

| MEA model | Shaft (MW / kWh/t) | Motor (MW / kWh/t) | Intercooling / aftercooling (MW) | TEG regeneration / rejection (MW) | Capture delivered (%) | Delivered cost (USD/t) |
|---|---|---|---|---|---|---|
| Baseline | 19.65 / 87.83 | 20.68 / 92.46 | 24.99 / 12.50 | 0.386 / 0.484 | 99.9886 | 59.05 |
| Full-Range | 19.66 / 87.91 | 20.70 / 92.53 | 25.01 / 12.50 | 0.386 / 0.484 | 99.9886 | 58.34 |
| PAS′-SO | 19.79 / 88.48 | 20.83 / 93.14 | 25.20 / 12.50 | 0.386 / 0.484 | 99.9884 | 59.26 |

## Proxy replay and mesh comparison

| MEA model | Proxy (USD/t) | Coupled at capture design (USD/t) | Redesign gain (USD/t) | 33-node capture (USD/t) | 33-node coupled (USD/t) | Coupled mesh change (USD/t) |
|---|---|---|---|---|---|---|
| Baseline | 57.9665 | 59.0485 | 0.0073 | 47.9222 | 59.0465 | +0.0053 |
| Full-Range | 57.2458 | 58.3403 | 0.0102 | 47.2012 | 58.3353 | +0.0052 |
| PAS′-SO | 58.1179 | 59.2533 | 0.0050 | 48.0620 | 59.2420 | -0.0063 |

## Fixed-kettle-pressure continuation

| MEA model | Kettle pressure (kPa) | Suction (kPa) | Shaft (MW) | Reboiler (GJ/t) | Total (USD/t) |
|---|---|---|---|---|---|
| Baseline | 150 | 149.22 | 20.94 | 3.5099 | 60.736 |
| Baseline | 165 | 164.28 | 20.38 | 3.4589 | 59.942 |
| Baseline | 180 | 179.33 | 19.88 | 3.4165 | 59.272 |
| Full-Range | 150 | 149.27 | 20.93 | 3.4404 | 59.858 |
| Full-Range | 165 | 164.33 | 20.38 | 3.3944 | 59.124 |
| Full-Range | 180 | 179.37 | 19.88 | 3.3559 | 58.505 |
| PAS′-SO | 150 | 149.00 | 20.94 | 3.5188 | 60.927 |
| PAS′-SO | 165 | 164.07 | 20.39 | 3.4702 | 60.058 |
| PAS′-SO | 180 | 179.12 | 19.89 | 3.4289 | 59.328 |

Between 150 and 180 kPa kettle pressure, shaft demand falls by about 1.06 MW and total cost falls by 1.35–1.60 USD/t. All six remaining design decisions were reoptimized at each fixed pressure. From 180 kPa to the free optima, the cost advantage narrows to 0.08–0.23 USD/t. The 393.149 K kettle and stripper-bottom-vapor temperature ceilings, stripper flood cap and 8 m minimum absorber height are active at all three coupled optima. The absorber flood cap is also active for Baseline and Full-Range. Stripper pressure drops at the selected coupled designs span 0.43–0.69 kPa and leave suction strictly interior to 105–250 kPa. Peak compressor discharge is 379.36 K.

## Numerical verification and branch outcomes

The fixed-proxy replay reproduces the retained Baseline and Full-Range results within 0.000001 USD/t on the new wheel. The accepted flashing starts agree within 0.000001 USD/t for each model. The largest absolute change on 33-node refinement is 0.0064 USD/t. These meet the Paper 2 0.05 USD/t multistart and 0.10 USD/t mesh targets.

Across the selected coupled designs on both meshes, the scaled primal violation is at most 7.66 × 10⁻⁸ and the largest scaled KKT defect is 2.48 × 10⁻⁷. The equality Jacobians have full row rank. The maximum absolute plant energy defect is 5.9 µW and the maximum relative component defect is 2.2 × 10⁻¹⁵. The compression-only first-law defect is below 0.06 µW. Stage isentropic residuals on the equivalent shaft-work scale are below 1 µW. The acceptance limits are 10⁻⁷ for scaled primal and relative components, 10⁻⁶ for scaled KKT, and the smaller of 1 W and 10⁻⁴ of the corresponding duty for energy.

At the isolated saturated feed, raising suction from 120 to 250 kPa reduces plant shaft work from 22.22 to 18.03 MW. The relative errors in both exact caloric derivative identities are below 10⁻¹⁴ across the recorded stage endpoint checks. The dense delivery molar density is 19.03 kmol/m³, 1.46% below the pure-CO₂ Span–Wagner reference. Substituting the reference dry-stage work and cooling duties at the same designs adds about 0.042 USD/t for each model. Varying TEG regeneration from 5 to 3 or 10 MJ/kg water removed shifts fixed-design cost by −0.016 or +0.041 USD/t across all three models. These checks preserve the cost ordering. They quantify the sensitivity of the conceptual comparison to the property extrapolation and the dryer-utility estimate.

Subcooled solves that passed KKT and the plant checks reached rich-letdown incipience. They have no matching flashing stationary point and are retained as branch-specific results. The high Full-Range cold start exhausted its standalone stripper initialization with a scaled residual of 286. Its condenser reflux trial reached 89.51 mol% CO₂, where the only stable density root was 68.39 mol/m³ on the gas side. At the same temperature and pressure the saturated water-rich reflux had 0.0682 mol% CO₂ and a liquid density of 55.06 kmol/m³. The high subcooled duplicate reproduced the same initialization refusal and was stopped.

The high PAS′-SO subcooled cold start reached the coupled NLP and exhausted its wall limit with a scaled primal violation of 15.93, dominated by the stripper CO₂ film flux equation. The plant energy defect was 0.259 MW and the absorber flood fraction was 0.8112 against the 0.80 cap. Repeating the three high starts with balanced unit states from the corresponding low-start branches, at the same seven initial decisions, resolved both initialization paths. The Full-Range flashing case returned the certified optimum in 45.9 s. The Full-Range and PAS′-SO subcooled retries reached the same incipient points as their low starts in 67.9 and 48.9 s. The archive retains the cold attempts, returned states and residuals, root probe, and retry requests.

## Calculation basis

The four-train NETL B31B.90 feed, 90% absorber capture, 30 wt% unloaded MEA, reference films in both beds, 0.80 flood cap, 393.149 K kettle ceiling, and Paper 2 tariffs and 2018 USD ledger apply to all three models. The capture boundary ends at the 313.15 K condenser vapor. The coupled boundary adds the compressor package, knockouts, dryer, and cooling to 15.27 MPa and 303.15 K. Costs per captured tonne use the condenser CO₂ rate. The separately reported delivered-tonne cost uses pipeline CO₂ after knockout losses. The compressed boundary follows the Issue #133 conceptual design. [NETL Exhibit A-5](https://www.netl.doe.gov/projects/files/NaturalGasCombinedCycleNGCCPowerPlantswithCarbonCaptureandExhaustGasRecycleEGR_101623.pdf#page=59) · [Issue #133](https://github.com/tannerpolley/MEA-Absorption-Column/issues/133) · [Paper 2 basis](../paper2_b31b_cost_opt/README.md)

Four wet stages increase pressure geometrically from stripper top pressure to 2.82 MPa and cool to 313.15 K with isothermal equilibrium separation. The TEG block drops pressure to 2.69 MPa, removes water to 500 mol ppm, and assumes zero dryer CO₂ vent loss. The impure aqueous knockout streams carry dissolved CO₂. Three dry stages end at 4.799, 8.560 and 15.270 MPa and cool to 313.15, 328.15 and 303.15 K. Each stage has 80% isentropic efficiency, and motor efficiency is 95%. The 313.15 K overlap uses both admitted phase declarations, with the cooled 303.15 K outlet evaluated on the dense liquid declaration.

The 185 kPa saturated anchor at 223,619.8061 kg/h captured CO₂ gives reference plant drivers of 277.9409 kg/h water removal and 12.50220 MW final cooling. The existing $59.674 million skid with a 22,918 hp reference sizes on aggregate shaft power. Dehydration and aftercooler accounts size on the solved plant-wide water removal and cooling duty. The utility ledger charges motor electricity, net cooler and dryer water rejection, and regeneration steam once. The packaged compressor lies outside capture-train shared service capital. These are Class 4 conceptual estimates.

## Thermodynamic checks

The water caloric interval permits both discharge temperatures of every stage at the specified trial limits. The bounds are 313.15–399.5 K for stages 1–6 and 328.15–399.5 K for stage 7. The native derivative checks use the identities ∂H/∂T = T∂S/∂T and ∂H/∂P − T∂S/∂P = 1/ρ on a molar basis. The Jacobian at an infeasible point with a negative implied dryer removal remains finite under the bounded sizing variables. The isolated train checks show lower shaft work as suction rises at fixed captured flow and saturated feed. At each selected design the four cold all-vapor knockout streams give native Gibbs descent witnesses, and the solved splits decrease Gibbs energy. At the dry ports the recorded finite trial sets have no descent witness, and the sampled 15.27 MPa cooling path has positive compressibility.

The 15.27 MPa aftercooler extrapolates beyond the 10 MPa pressure advisory, and the hot ports extend above the 353.15 K working temperature advisory. The native dry-stage results are compared with matched pure-CO₂ Span–Wagner density, enthalpy increments, and efficiency-matched work, using CoolProp 7.2.0. The property record also includes CO₂ solubility in water at 313.15 K and both phase compositions at 323.15 K, each at 2.53 MPa. Those observations check the water partition separately from the dry-stage reference. [Span–Wagner equation](https://doi.org/10.1063/1.555991) · [Spycher et al., Appendix A](https://doi.org/10.1016/S0016-7037(03)00273-4)

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Reproduction and records

Use the run commit and pinned Engine wheel in [provenance.json](provenance.json). Run the serial driver with OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to 1, supplying EPCSAFT_HSL_LIBRARY for MA57. Each branch has a hard wall deadline, a separate solver limit, and its own request, worker output, checkpoint and result. The independent property audit uses a temporary CoolProp 7.2.0 overlay through uv. The driver, audit and readout are in [the Issue #133 scripts](../../../scripts/issue133_co2_compression/).

[summary.csv](summary.csv) holds selected comparisons and fixed-pressure points. [attempt_summary.csv](attempt_summary.csv) holds all branch dispositions, including certificates, active limits and multipliers. [attempts.tar.xz](attempts.tar.xz) contains the lossless branch records and logs. [verification.txt](verification.txt) records the numeric and repository check results. This run is supporting evidence pending scientific review and promotion.
