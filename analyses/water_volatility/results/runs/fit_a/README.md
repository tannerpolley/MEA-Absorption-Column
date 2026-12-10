# Fit A water volatility over aqueous MEA

The water-pressure measurements support a small positive bias at the hot Case 7C taps and a larger, less certain bias at cooler states. At 2.4–4.8 m, the fit A fugacity is about **2.4–2.9% high**, by interpolation of the Mahi et al. measurements near 30 wt% MEA. The implied **2.3–2.8% decrease** is within their 4% relative water-pressure uncertainty. A 20% decrease would require a +25% bias on this comparison basis. The observed biases give no experimental basis for a uniform decrease of that size. [Mahi et al. (2022), Table 5](https://hal.science/hal-04756658v1)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/water_volatility/issue127-pre-cleanup/analyses/water_volatility/results/runs/fit_a/water_volatility.png)

## Measurements and fit A predictions

The [input CSV](../../../inputs/water_partial_pressure.csv) identifies each experimental temperature, MEA concentration and basis, CO₂ loading, vapor pressure quantity, PDF hash, and table locator. Mahi reports 30 wt% MEA for the ternary rows and the liquid MEA mole fraction for the binary rows. Hilliard reports the individual molalities of the nominal 7 m series. Kim's binary subset spans the nominal absorber composition using measured liquid and vapor mole fractions. Xu's dissertation supplies the FTIR data at high temperature, with inferred loadings for the loaded samples.

Fit A solves the nine-species liquid at the measured temperature, analytical feed and reported or estimated pressure. The unloaded calculation uses the neutral MEA–water pressure root at exact zero CO₂. The measured binary water pressure is `P(1 − y_MEA)` for Kim and the tabulated water pressure for the other sources. The vapor estimate uses the column's neutral ePC-SAFT parameters at the reported partial pressures. The measured vapor composition fixes the water fugacity coefficient, `φᵥ`, for the comparison. The signed error is `100 [fₗ,fit A/(φᵥ p_H₂O,obs) − 1]`. The CSV also has the equivalent pressure `fₗ,fit A/φᵥ` and the ideal-vapor comparison. These are liquid property comparisons at specified states.

Hilliard used an atmospheric N₂ carrier. The pressure estimate uses 101.325 kPa and assigns the remainder of the reported partial pressures to N₂. Mahi added He for sampling below atmospheric pressure. Their tabulated condensable pressures define the carrier-free estimate for `φᵥ`; missing minor partial pressures are omitted from that estimate. The liquid calculation uses 101.325 kPa or the sum of known partial pressures if higher. Replacing the He with N₂ at 101.325 kPa changes the loaded bias by at most 0.8 percentage points in the data with water measurements. For Kim and Xu, the gas calculation uses the tabulated pressure and omits the small MEA contribution to the vapor coefficient. Xu's unloaded reported pressures are solvent subtotals in N₂O-carrier experiments, so they serve as pressure estimates. The gas effect of that carrier is unquantified.

| Nominal T (°C) | Source and liquid basis | Loadings (mol/mol) | Rows | Mean signed bias (%) | Range (%) |
| ---: | --- | --- | ---: | ---: | ---: |
| 40 | Hilliard, 7 m series | 0.153–0.518 | 23 | +0.4 | −1.2 to +2.1 |
| 40 | Mahi, 30 wt% | 0.128–0.549 | 9 | +11.8 | +6.5 to +17.2 |
| 60 | Hilliard, 7 m series | 0.114–0.544 | 6 | +7.3 | +6.1 to +9.0 |
| 60 | Mahi, 30 wt% | 0.128–0.549 | 9 | +7.9 | +4.2 to +11.9 |
| 80 | Mahi, 30 wt% | 0.128–0.512 | 8 | +1.7 | −2.6 to +7.3 |
| 120 | Xu, 6.87–6.90 m | 0.324–0.351 | 2 | +9.4 | +5.5 to +13.2 |
| 40–80 | Mahi, 30 wt% binary | 0 | 3 | +1.7 | −1.6 to +3.9 |
| 40–73 | Hilliard, 7 m binary | 0 | 9 | +7.6 | −14.1 to +22.1 |
| 40–100 | Kim, MEA–water binary | 0 | 8 | +0.1 | −0.4 to +0.5 |
| 80–120 | Xu, 6.87–6.97 m binary | 0 | 6 | −7.4 | −14.8 to −2.5 |

The 40 °C loaded series disagree by 11 percentage points in mean bias. Near a loading of 0.35, Hilliard gives −0.6 to +1.0% and Mahi gives roughly +9–11% at adjacent loadings. This difference exceeds the reported concentration or pressure repeatability and remains unresolved. At 60 °C the two series agree on a positive bias, with overlapping error ranges. At 80 °C the three Mahi rows at loadings 0.322, 0.399 and 0.404 give +1.8, +0.9 and +1.0%, respectively. The largest 80 °C error (+7.3%) occurs at 0.512, above the Case 7C loading range.

Hilliard's water column was outside the fit A objective, which used Hilliard CO₂ pressures and species data. Mahi's pressures provide separate experimental evidence. Kim reports pressure-controller uncertainty of ±0.3 kPa and vapor MEA mole-fraction uncertainty of ±0.001. Hilliard and Xu cite 2% expanded uncertainty for FTIR vapor concentration. The Hilliard binary scatter and the 183–207 kPa range among Xu's three nominal 120 °C binary measurements are larger than those figures suggest. Xu's loaded water pressures are from FTIR, with loading inferred from the measured CO₂ pressure using the thesis correlation because of liquid sampling flash. The high-temperature results are limited by this basis and by extrapolation beyond fit A's 40–80 °C working conditions. No loaded 100 °C measurement with independently determined water pressure was located. [Hilliard (2008), Appendices D.1 and D.4](https://sites.utexas.edu/rochelle/wp-content/uploads/sites/3310/2015/02/Hilliard-2008-A-Predictive-Thermodynamic-Model-for-an-Aqueous-Blend-of-Potassium-Carbonate-Piperazine-and-Monoethanolamine-for-Car.pdf) · [Kim et al. (2008), Tables 6–7](https://doi.org/10.1021/je800290k) · [Xu (2011), Tables 3-1 and 3-2](https://sites.utexas.edu/rochelle/wp-content/uploads/sites/3310/2015/02/Xu-2011-Thermodynamics-of-CO2-Loaded-Aqueous-Amines.pdf)

One Mahi row at 353.3 K and loading 0.549 reports CO₂ pressure and leaves the water pressure blank. The model fugacity is retained and a bias is undefined. Two nominal 120 °C loaded Xu rows at 120.3 and 120.4 °C exceed the Engine's 393.15 K reaction-correlation limit. The 393.15 K substitutions give +0.9 and +4.5% relative to the measured vapor references, respectively, and appear only in the boundary comparison column. The binary root requires no reaction correlation and is evaluated at source temperatures.

### Pressure sources screened

- Aronu et al. Table 4, p. 6397, reports total pressure at 100 and 120 °C, with model-calculated CO₂ pressure, and CO₂ partial pressure alone at 40–80 °C. Section 2.1 uses model solvent pressures in the low-temperature IR correction. Figure 14 reproduces Hilliard's water data. [Aronu et al. (2011)](https://doi.org/10.1016/j.ces.2011.08.042)
- Xu and Rochelle Table 1, p. 119, gives total pressure and calculates CO₂ pressure after subtracting solvent partial pressures by Raoult's law. That difference recovers their solvent assumption. Xu's separate dissertation FTIR experiments supply the independent water signals in this comparison. [Xu and Rochelle (2011)](https://doi.org/10.1016/j.egypro.2011.01.031)
- Wagner et al. Tables 2–5, pp. 886–888, report low-pressure CO₂ data and high-pressure total pressures. The authors use calculated solvent partial pressures to convert high-pressure totals. The Jou et al. total-pressure reduction also uses a Raoult-law solvent correction. [Wagner et al. (2013)](https://doi.org/10.1021/je301030z) · [Jou et al. (1995)](https://doi.org/10.1002/cjce.5450730116)
- Nguyen et al. Table 1 reproduces the same Hilliard water values. Kim compares the measured binary pressures with Nath and Bender and Tochigi in Figures 3–4. The selected independent binary benchmarks are Kim and Mahi. [Nguyen et al. (2010)](https://doi.org/10.1016/j.ijggc.2010.06.003) · [Kim et al. (2008)](https://doi.org/10.1021/je800290k)

## Case 7C

The [65-node profile](../../../../species_film/results/runs/seven_case/7C/species_n65_m96/attempt.json.gz) supplies bulk liquid temperature, pressure, analytical CO₂ and H₂O flows, and constant MEA flow. The table reports predictions along that profile at approximately 107.4–107.7 kPa. At each state, interpolate the Mahi bias first in loading within each isotherm, then between the actual interpolated temperatures. Carry the resulting relative bias from 30 wt% to the actual MEA mass fraction. At identical temperature, loading and pressure, reducing MEA from 30 wt% to the profile's 27.7–29.0 wt% raises fit A fugacity by 0.4–1.2%. This determines the model's concentration response. Experimental transfer of the relative bias to the 7C concentration remains an assumption.

| Height (m) | Liquid T (°C) | Loading (mol/mol) | Fit A fₗ (kPa) | Estimated bias (%) | Implied change from fit A (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 54.10 | 0.437 | 13.66 | +12.0 | −10.7 |
| 1.2 | 70.47 | 0.406 | 28.61 | +6.4 | −6.0 |
| 2.4 | 74.12 | 0.384 | 33.38 | +2.9 | −2.8 |
| 3.6 | 75.98 | 0.368 | 36.04 | +2.5 | −2.5 |
| 4.8 | 76.99 | 0.358 | 37.56 | +2.4 | −2.3 |
| 5.22, water-flow peak | 77.09 | 0.356 | 37.71 | +2.4 | −2.3 |
| 6.0, lean inlet | 44.70 | 0.340 | 8.51 | +8.8 | −8.1 |

Changing the Mahi gas correction to the 1 atm N₂ estimate raises the estimated bias at the four upper taps by 0.6–0.7 percentage points. The ideal-vapor calculation lowers it by 0.9–1.0 points. The figure band propagates the reported 4% pressure uncertainty at fixed vapor coefficient and omits interpolation and composition-transfer uncertainty.

The #105 −20% probe cooled the 3.6 and 4.8 m taps by 15.64 and 25.09 K, warmed the 1.2 m tap by 1.89 K, and raised capture by 15.68 points. The +20% probe cooled the four upper taps by 3.43–4.09 K and raised capture by 5.17 points. The −10% probe mainly cooled the highest tap. Water transfer remains a mechanism for the predicted hot region. The property evidence supports smaller, state-dependent discrepancies and leaves their effects on the coupled column unresolved. The cooler lean inlet bias also depends on which 40 °C series is used. No column probe was run with the measurement-derived profile. [Case 7C diagnosis](../../../../nccc_validation/results/runs/issue105_energy/README.md)

## Replay and numerical checks

Run from the repository root after `bash scripts/setup_environment.sh`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python analyses/water_volatility/scripts/evaluate.py
OMP_NUM_THREADS=1 uv run --frozen python analyses/water_volatility/scripts/plot.py
OMP_NUM_THREADS=1 uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```

[Input identities](inputs.json) record the fit A files, Engine wheel and retained profile. [Measurements](measurements.csv) preserves all 86 rows including the missing observation and the two reaction-limit comparisons. [Case 7C](case_7c.csv) preserves the 65 nodes and four interpolated taps. All evaluated liquid states give finite, positive fugacities. Loaded component and charge balance errors are below 4 × 10⁻¹² mol, negligible for the reported percent biases. The Engine wheel verification and a direct check of the column phase fugacity at 4.8 m complete the numerical checks. These checks verify the property calculation. The tabulated pressures provide experimental evidence for water volatility and the archived sensitivity probes supply model predictions of column response.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
