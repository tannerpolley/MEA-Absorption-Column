# Case 7C absorber temperature diagnosis

[Issue #105](https://github.com/tannerpolley/MEA-Absorption-Column/issues/105) concerns a broad hot region in the species-film and reduced-film predictions. The predicted region is maintained by internal water evaporation and condensation. Reducing water volatility shifts the condensation region down the bed. The pilot measurements do not identify which model or input error accounts for the discrepancy.

## Temperature taps and terminal balances

Morgan et al. (2020), Table 1, Appendix C p. 22 and Table C2, place the five taps at 0.0, 1.2, 2.4, 3.6 and 4.8 m above the bottom of the lowest 6 m bed. The source coordinate increases downward. The model increases upward with gas entering at 0 m and liquid at 6 m. Table C2 reports packing temperatures of 54.9, 51.4, 54.7, 58.2 and 51.2 °C in that order. The source gives no phase designation for the taps. Figure C5 also shows a shape error in the published Aspen model. [Morgan et al. (2020)](https://doi.org/10.1016/j.apenergy.2020.114533)

At 65 trapezoidal nodes, signed liquid temperature errors in K are −0.80, +19.07, +19.42, +17.78 and +25.79 for the species film, and −1.13, +18.02, +18.30, +16.83 and +25.12 for the reduced film. The upper four species-film vapor and liquid predictions differ by at most 0.41 K. Refining to 129 nodes moves the liquid taps by at most 0.004 K in either model. At 129 nodes, the upwind-to-trapezoidal reduced-film change is −2.13 points in capture and at most 0.80 K at the liquid taps.

Inlet flows reproduce the Table A1 conversion in `build_nccc_cases.py` with the reported wet-mass reading and saturated inlet gas. The measured rich stream is converted using the reported loaded mass, loading and CO₂-free MEA fraction. Measured outlet dry gas uses the reported dry CO₂ fraction and conserved total dry inerts, with saturation at measured outlet gas T/P. Using reported capture instead of the dry CO₂ fraction gives the second reconstruction. All gaps are outlets minus inlets.

| Balance gap | Species-film profile | Table A1 dry CO₂ | Table A1 capture |
| --- | ---: | ---: | ---: |
| Apparent water (mol/s) | 0 | +5.059 | +5.056 |
| Apparent CO₂ (mol/s) | 0 | +0.387 | +0.350 |
| MEA (mol/s) | 0 | +0.982 | +0.982 |
| Total mass (kg/h) | 0 | +605 | +599 |
| Total enthalpy (kW) | <0.001 in magnitude | −1,686 | −1,671 |

Even with zero outlet vapor water, the apparent water excess is +4.38 mol/s. The large unreconciled enthalpy gaps include formation enthalpy for unmatched species. Preserving measured capture and outlet temperatures, assumed outlet saturation and conserved feed components implies rich mass 5,528 kg/h versus 6,127 reported, and an enthalpy gap of −10.15 kW. This is a conditional heat balance. Case 7C outlet gas humidity was unreported, and the other six cases also show excess reconstructed terminal mass (+236 to +643 kg/h).

## Interpretation and numerical checks

In the species film 3.805 mol/s of water evaporate by 5.22 m and 3.778 mol/s recondense above it. Net evaporation is 0.027 mol/s. Trapezoidal integration of interphase water transfer times the vapor-minus-apparent-liquid partial enthalpy gives 158.4 kW of evaporation cooling below the peak and 159.3 kW of condensation heating above it. CO₂ absorption supplies 53.1 kW over the entire bed on the same basis. Cases 1C–6C also have this mechanism. They recondense 71–79% of the evaporated water versus 99% in 7C, and condense 3.19–3.81 mol water per mol CO₂ captured versus 5.83 in 7C. Case 7C also has the highest lean loading (0.34 mol/mol) and wet-basis liquid-to-gas mass ratio (5.41 versus 2.84–4.11).

Suppressing water transfer cools the four upper taps by 13.1, 19.6, 25.5 and 30.3 K at 33 nodes and raises capture by 27.44 points. The corresponding 17-node changes differ by at most 0.15 K and 0.03 points. In Case 3C the 17-node capture response is +11.50 points. Case 7C's minimum bulk CO₂ fugacity gap is 510 Pa in the species film (minimum relative gap 18.1%) and 993 Pa in the reduced film (29.7%). Lowering lean loading by 0.01 mol/mol raises reduced-film capture by 3.24 points and warms the upper taps by 0.43–0.59 K. The two retained solutions sustain a finite bulk CO₂ driving force throughout the bed.

`probe_responses.csv` gives signed tap and capture responses and solver residuals. A 20% decrease in liquid water fugacity moves the water-flow peak from 5.12 to 1.85 m at 33 nodes. The upper taps shift by +1.90, −1.91, −15.64 and −25.09 K, and capture rises by 15.68 points. A 20% increase cools all four taps by 3.43–4.09 K and raises capture by 5.17 points. The 10% decrease mainly cools the highest tap.

Volatility changes affect the interface closure only. Heat capacity and absorption enthalpy change the liquid caloric balance at fixed equilibrium. The wall sink is $U\pi D(T_L-298.15\,\mathrm{K})$ per metre. At $U=20$ W/(m² K) it removes 10.23 kW, cools the upper taps by 1.18–3.73 K and raises capture by 6.54 points. These sensitivities leave property adoption open.

At the larger heat-capacity steps (+10%, +20%) and wall coefficient (100 W/(m² K)), the best returned scaled residuals were 0.134, 0.652 and 0.109. Their largest liquid energy cell defects were 4.26, 16.25 and 5.49 kW. The line searches made limited progress within the run limits and the returned profiles remain available.

Run `budgets.py` and `summarize.py` from the repository root with `uv run --frozen python`. Each probe directory contains inputs, logs, and returned values where available. The initial 33-node process timeouts have inputs and logs only. The initial baseline setup lacked the bound policy. Subsequent runs read it from the archived scales. To replay a probe under a 60 s process limit, set the thread counts to one and give `probe.py CASE PROBE --nodes N --output-root .tmp_local/issue105_replay`. Pass the recorded prior profile to `--restart` for a warm restart. The 33-node baseline passes the archived 10⁻⁷ scaled-residual target. The final Engine integration check passed. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
