# Finite-rate absorption of CO₂ into aqueous MDEA at Shahid R2

The resolved film predicts **45.33% adiabatic and 54.39% cooled dry CO₂ removal**, against 55.8% measured. At the cooled anchor the six-tap RMSE falls from 6.25 points with Wellek to 4.37 with the finite-rate film. The cooled outlet is 17.56 mol% dry CO₂ against 17.0 mol% measured. Its largest downstream dry-composition residual is +6.36 points at 1.02 m from the gas inlet. Cooling, packing transfer and loaded transport all influence this comparison. Outlet agreement alone cannot identify them.

![Shahid gas CO₂ taps with predicted gas composition and liquid temperature in the two wall scenarios](profiles.png)

### Film and wall attribution

All entries use the same 35-node axial grid. The species film uses 24 film cells. The matched finite-rate rows keep the Wellek inputs for Camacho kinetics, free-amine diffusivity and omission of the hydroxide channel. The standard finite-rate rows apply the loaded free-amine diffusivity, Versteeg kinetics and the hydroxide channel. The fine-grid values and errors appear below.

| Wall | Closure | Dry removal % | Wet removal % | Six-tap dry RMSE pp | Peak liquid K | Wall duty W |
|---|---|---:|---:|---:|---:|---:|
| Adiabatic | Wellek, Part A | 45.61 | 45.69 | 8.11 | 348.2 | 0.0 |
| Adiabatic | Finite rate, matched inputs | 45.35 | 45.42 | 6.50 | 348.3 | 0.0 |
| Adiabatic | Finite rate, standard | 45.33 | 45.40 | 6.40 | 348.3 | 0.0 |
| Adiabatic | Four-reaction equilibrium | 45.37 | 45.44 | 6.72 | 348.3 | 0.0 |
| Cooled | Wellek, Part A | 56.05 | 56.11 | 6.25 | 339.3 | 144.4 |
| Cooled | Finite rate, matched inputs | 54.58 | 54.64 | 4.47 | 336.8 | 129.6 |
| Cooled | Finite rate, standard | 54.39 | 54.45 | 4.36 | 336.5 | 128.4 |
| Cooled | Four-reaction equilibrium | 54.85 | 54.91 | 4.78 | 337.1 | 132.4 |

### Controlled changes at the cooled anchor

Changes are relative to Versteeg + OH⁻, Weiland, unloaded Alvarez surface tension, nominal Walden mobilities and Tsai/Chinen packing. The tap column gives the largest absolute change in predicted dry CO₂ mole fraction at a Shahid tap.

| Change | Dry removal % | Removal Δ pp | Max tap Δ pp | Six-tap dry RMSE pp |
|---|---:|---:|---:|---:|
| Reference | 54.39 | ≈0 | 0.00 | 4.36 |
| Versteeg, OH⁻ off | 54.39 | ≈0 | 0.00 | 4.36 |
| Pacheco, OH⁻ on | 54.44 | +0.06 | 0.09 | 4.40 |
| Pacheco, OH⁻ off | 54.44 | +0.06 | 0.09 | 4.40 |
| Camacho, OH⁻ on | 54.46 | +0.07 | 0.11 | 4.41 |
| Camacho, OH⁻ off | 54.46 | +0.07 | 0.11 | 4.41 |
| Pinto loaded viscosity | 52.74 | -1.64 | 0.63 | 4.12 |
| Surface tension −8.4% | 54.45 | +0.07 | 0.10 | 4.41 |
| Surface tension +8.4% | 54.33 | -0.06 | 0.09 | 4.32 |
| Low ionic mobilities | 52.82 | -1.57 | 2.16 | 3.34 |
| High ionic mobilities | 54.99 | +0.60 | 1.44 | 4.95 |
| MDEAH⁺ neutral Stokes reference | 54.06 | -0.32 | 0.62 | 4.10 |
| BX wetted area only | 54.55 | +0.16 | 0.36 | 4.50 |
| BX geometry and wetted area | 54.67 | +0.28 | 0.56 | 4.59 |
| BX geometry, wetted area and transfer | 58.01 | +3.62 | 11.11 | 8.09 |

Pinto lowers cooled removal by 1.64 points. The full BX proxy raises it by 3.62 points and worsens the six-tap RMSE to 8.09 points. Swapping only wetted area to Rocha BX (holding Tsai packing geometry fixed for transfer, holdup and pressure drop) accounts for +0.16 points (54.55%), while changing both packing geometry and wetted area accounts for +0.28 points (54.67%, a 0.122 pp removal / 0.202 pp tap difference at 1.36 m). The two ionic-mobility bounds span 52.82–54.99% removal. These shifts exceed the outlet response to the measured kinetic laws and to the surface-tension analogue.

### Mesh and conservation

| Wall | Mesh change (axial × film) | Dry removal change pp | Max dry / wet tap change pp |
|---|---|---:|---:|
| Adiabatic | 35×24 → 35×48 | 0.0003 | 0.003 / 0.003 |
| Adiabatic | 35×48 → 35×96 | 0.0001 | 0.001 / 0.001 |
| Adiabatic | 35×96 → 69×96 | 0.0004 | 0.013 / 0.012 |
| Cooled | 35×24 → 35×48 | 0.0037 | 0.003 / 0.003 |
| Cooled | 35×48 → 35×96 | 0.0009 | 0.001 / 0.001 |
| Cooled | 35×96 → 69×96 | 0.0017 | 0.008 / 0.008 |

From the coarsest to the finest mesh, the largest changes across both wall scenarios were 0.0063 pp in removal and 0.017 pp at a tap, within the 0.05 and 0.1 pp limits. All 26 final column cases passed their physical checks. Across them, the largest material span or cell defect was 2.8e-17 mol/s (limit 10⁻¹²), and the largest energy span or cell defect was 5.1e-10 W (limit 10⁻⁵). The maximum scaled film equation was 8.2e-07, and the worst omitted-cation, charge, current or elemental-flux check was 4.1e-09 (limit 10⁻⁶). The [final profiles and per-case logs](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/mdea_shahid_r2/issue127-pre-cleanup/analyses/mdea_shahid_r2/results/runs/issue102_part_b_species_film/final) preserve the full composition/source unknowns, grid, film faces, physical balance errors and wall limits. [Machine-readable summary](summary.csv)

## Comparison basis

Shahid Table 3 gives seven gas CO₂ mole fractions along a 2.04 m bed in a 46 mm ID absorber. R2 used 3 mol/L aqueous MDEA, 5.983 L/h of solution, 1.8 kg/h of gas and 40 bar. Dry removal is 100(1 − y_out/y_in), with 38.5 mol% at the gas inlet and 17.0 mol% measured at the outlet. Tap RMSE covers the six observations downstream of the gas inlet, in percentage points of gas CO₂ mole fraction. Positive height runs from the gas inlet to the liquid inlet. Wet compositions and tap-by-tap predictions are in [summary.json](summary.json). [Shahid et al. (2021), §2.1 and Table 3](https://doi.org/10.1016/j.jngse.2021.103829)

The calculations share B1 liquid thermodynamics, the CO₂/H₂O/CH₄ vapor, the 3 mol/L volumetric inlet condition, native vapor partial enthalpies, and the wall scenarios defined in Part A. The once-through feed is assigned 303.15 K and 0.01 mol CO₂/mol MDEA. The gas enters at 303.15 K with an assumed water mole fraction of 10⁻⁶ and methane as the dry balance. The liquid wall loss per unit length is U_w πDᵢ(T_L − 298.15 K). Shahid did not measure the R2 wall duty, ambient temperature, axial temperatures, detailed packing characteristics, inlet loading or complete inlet moisture and gas composition. The calculated temperatures and the sensitivity to wall cooling therefore describe scenarios. [Part A](../issue102_part_a_thermal_pinch/README.md) · [Original physical basis and hashes](../issue102_exploratory_r2/basis.md)

## Film and transport

The liquid film resolves CO₂, H₂O, HCO₃⁻, CO₃²⁻, H₃O⁺, OH⁻, MDEA and MDEAH⁺. Three instantaneous equilibria constrain water autoionization, bicarbonate dissociation and MDEAH⁺ dissociation. The two finite channels represent CO₂ + MDEA + H₂O ⇌ MDEAH⁺ + HCO₃⁻ and CO₂ + OH⁻ ⇌ HCO₃⁻. Their forward rates are k_M c_CO₂ c_MDEA and k_OH c_CO₂ c_OH in mol/(m³ s) at each film cell. The reversible factor for each is 1 − Q/K. The common-standard conversion adds the same stoichiometric activity shift to ln Q and ln K for every native row, including the 1-bar dissociation constant at 40 bar. In the equilibrium-film case the fourth independent affinity is zero throughout the cell interiors. All study kinetics use the published forward constants at 1.0×. The separate accelerated rate in the unit test checks the equilibrium limit. [Pacheco and Rochelle (1998), Eqs. 6–11](https://doi.org/10.1021/ie980123g) · [B1 reaction rows](../issue102_exploratory_r2/liquid-reactions.json)

| Forward law | k in m³/(mol s), T in K | Evidence and range |
|---|---|---|
| Versteeg and van Swaaij | 1.19 × 10⁵ exp(−5103/T) | MDEA, 293–333 K. [Eq. 4](https://doi.org/10.1016/0009-2509(88)87018-0) |
| Pacheco | 2.576 × 10⁶ exp(−6024/T) | MDEA, 298–373 K. Eq. 8 reports the Pacheco measurement and compares it with earlier work including Rinker. [Pacheco and Rochelle](https://doi.org/10.1021/ie980123g) |
| Camacho | exp(22.4 − 6243.5/T)/1000 | MDEA, 288–313 K and 0.1–3 M. The hotter bed extrapolates the law. [Camacho et al.](https://doi.org/10.1002/kin.20375) |
| Gondal | 2.327 × 10⁸ exp(−5090.9/T) | OH⁻ channel, 298–333 K source interval. [Gondal et al.](https://doi.org/10.1016/j.ces.2014.10.038) |

The diagonal electrochemical diffusion law enforces zero current at every face. A common solvent-frame velocity and water source account for H and O transport. The neutral mobilities use the fixed-background thermodynamic factor ∂ln fᵢ/∂ln cᵢ for each named solute. CO₂ diffusivity uses the Versteeg water value multiplied by (η_water/η_loaded)^0.8. Free MDEA uses Snijder Eq. 12 at the analytical MDEA concentration and the loading correction (η_unloaded/η_loaded)^0.6. Liquid viscosity also enters packing holdup and transfer. The three-component gas retains the Wilke viscosity, Fuller CO₂ and water diffusivities, Pr = 0.75 heat transfer and native methane-rich vapor properties. [Snijder et al.](https://doi.org/10.1021/je00011a037) · [R2 gas and liquid transport](../issue102_exploratory_r2/basis.md)

The inorganic ions use dilute-water diffusion coefficients with Walden T/η scaling. Han and Wee's dilute MDEAH⁺ conductivity of 46.51 S·cm²/mol gives D⁰ = 1.24 × 10⁻⁹ m²/s at 298.15 K by Nernst–Einstein. Loaded-solution mobility is conditional on that extrapolation. The low/high cases jointly divide/multiply HCO₃⁻ and CO₃²⁻ by 2 and OH⁻, H₃O⁺ and MDEAH⁺ by 3. A separate cation-only case uses a 0.748 × 10⁻⁹ m²/s neutral Stokes reference with the other ions fixed. [Han and Wee, conductivity comparison](https://doi.org/10.1002/ghg.2059) · [Inorganic references and bounds](../../../../../analyses/rigorous_film_inputs/transport/ionic_diffusivities.json)

## Independent loaded-viscosity comparison

R2's CO₂-free inlet concentration is 34.8 mass% MDEA. Shokouhi Table 2 supplies independent measurements at 45 mass% up to and beyond a loading of 0.84. Rows below use corrected loading and the measured viscosity and expanded uncertainty. The mean absolute relative deviations use every available viscosity at 303.15, 323.15 and 343.15 K. [Shokouhi et al. (2015), Table 2](https://doi.org/10.1016/j.fluid.2015.06.034) · [All measured and calculated values](viscosity.csv)

| T (K) | Loading | Measured (mPa·s) | Weiland | Pinto reconstruction | All seven rows, AARD Weiland / Pinto |
|---:|---:|---:|---:|---:|---:|
| 303.15 | 0.867 | 12.60 ± 0.42 | 8.82 | 10.24 | 26.2% / 18.7% |
| 323.15 | 0.846 | 6.32 ± 0.32 | 4.10 | 6.76 | 29.2% / 9.1% |
| 343.15 | 0.807 | 3.50 ± 0.28 | 2.18 | 5.45 | 30.5% / 38.2% |

Across the 21 measurements, the mean absolute relative deviations are 28.6% for Weiland and 22.0% for Pinto. Pinto improves the cooler predictions and overpredicts rich-solution viscosity at 343.15 K. Weiland remains the comparison anchor. Both correlations extrapolate in composition or loading across the R2 bed. Pinto Table B.13 contains 24 measured viscosities at 50 mass% and only four loadings, 0.0452–0.1863. Pinto also included Weiland data in the fit. Our NRTL-DVIS reconstruction uses Pinto Eqs. 3–6 and 13–16 and Tables 3 and 5, with R = 6.48803, mole fractions of apparent water/MDEA/CO₂, the conventional column-wise NRTL sum, and zero pure-CO₂ log-viscosity contribution in the mPa·s convention. The printed Eq. 14 interchanges the numerator pair indices relative to its denominator. The conventional indexing reproduces the Table B.13 series with 4.99% AARD against 5.05% in Table 7. The pure-CO₂ contribution is an implementation assumption. [Pinto et al. (2017), Tables 3, 5, 7 and B.13](https://doi.org/10.1016/j.ces.2017.05.044) · [Weiland et al. (1998)](https://doi.org/10.1021/je9702044)

## Surface tension and packing

The base area correlation uses the unloaded Alvarez surface tension. The ±8.4% sensitivity applies the change directly to surface tension at every node. Fu Table 4 measured carbonated MEA–MDEA blends. Its upper change supplies the magnitude of an analogue perturbation, including a downward sensitivity of equal magnitude. R2 lacks a loaded neat-MDEA surface-tension measurement. [Fu et al. (2013), Table 4](https://doi.org/10.1016/j.fluid.2012.10.013) · [Alvarez et al.](../issue102_exploratory_r2/basis.md)

Shahid describes 316 stainless-steel packing at 500 m²/m³. The Tsai/Chinen case uses the Part A void fraction of 0.95 and Mellapak-analogue transfer constants. The Sulzer BX proxy uses 492 m²/m³, void fraction 0.90, 60° corrugations and an assumed 8.9 mm corrugation side. Rocha–Bravo–Fair Eq. 14 gives the wetted gauze area. The geometry/area comparison retains the reference transfer laws with the BX geometric constants. The full transfer comparison also uses Eqs. 5–7 and 9 with C_E = 0.9. Both retain the common liquid-holdup and pressure-drop laws. The published BX wetting and transfer evidence comes from distillation. The grade, corrugation side, voidage, wetting and transfer coefficients of Shahid's installed packing are unmeasured. [Rocha et al. (1993), hydraulic model](https://doi.org/10.1021/ie00016a010) · [Rocha et al. (1996), Table 1 and Eqs. 5–14](https://doi.org/10.1021/ie940406i) · [BX corrugation dimension](https://research.tue.nl/files/2991195/201010275.pdf)

## Reproduction and provenance

Run from the repository root with the frozen Python environment and OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS all set to 1. The column uses the shared conservative trapezoidal collocation and exact Engine derivative callbacks. IPOPT solves the simultaneous column and film system with a limited-memory Hessian. Native B1 bulk speciation uses MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

The non-editable Engine wheel is commit `38fba6d496b64f932c3235359f86fc4ffa7393cf`, SHA-256 `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. The B1 parameter and caloric hashes, liquid reaction JSON, three-component vapor parameters, feed observations and original literature identities are recorded in the [R2 basis](../issue102_exploratory_r2/basis.md). The two viscosity tables were transcribed from Zotero PDF attachments `WTHIWYRC` (Shokouhi, SHA-256 `f1451c2c7e8ab6b5b9ea15a4e3acebb3defd8650f6d36786490dfa86dd75f0ae`) and `N5GXJQE5` (Pinto, SHA-256 `0f6dc6b675984ded249964b805e0f6cee49fc2958a12959824f2f3dd466b574b`). Pacheco Eqs. 7–10 were checked against attachment `GTSVAWLV`. Rocha Table 1 and gauze Eq. 14 were checked against `N3G32JZQ`, and Fu Table 4 against `4AV5EFZT`.

The initial nine-node, six-cell solution uses the retained seven-state Part A profile. Axial interpolation preserves the original height coordinate. Subsequent solves interpolate the bulk states by height and the film profiles at their physical grid faces. The [preliminary solves](attempts/) supplied the starting profiles for the final cases. The [pilot and BX continuation](qualification/) retain the earlier attempts. The direct change from Tsai/Chinen to full BX produced a scaled residual of 4.0 × 10⁶ and an 11.7 kW energy imbalance. A first step of 25% in log transfer coefficients also exceeded the film domain. Starting from the BX geometry solution, fractions of 0.10, 0.20, 0.35, 0.50, 0.65, 0.80 and 1.00 reached the full BX transfer laws and met the balance checks. The final case uses those laws at their published magnitude.

To reproduce the 25 final cases on their locked `epcsaft 0.1.2` wheel (`38fba6d496b64f932c3235359f86fc4ffa7393cf`) and regenerate the figure and tables, run the following from a checkout at historical commit `6e5a9f7a` (prior to the #119 `v0.2.2` migration) after `bash scripts/setup_environment.sh`. The campaign uses the retained starting profiles, two worker processes at most, and a 1,600 s wall limit per case.

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=analyses/mdea_shahid_r2/scripts/issue102_part_b_species_film
replay=.pse-runs/mdea_shahid_r2/issue102_part_b_species_film/replay
uv run --frozen python "$r/campaign.py" --workers 2 --output "$replay/cases"
uv run --frozen python "$r/summarize.py" --attempts "$replay/cases" --output "$replay"
uv run --frozen python "$r/viscosity_check.py"
timeout 360 uv run --frozen python "$r/check_mea.py" .tmp_local/mea3c.npz --solve
timeout 120 uv run --frozen pytest -q tests/test_mdea_species_film.py
timeout 60 uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```

## Verification

At 40 bar, the B1 tests cross three temperatures with loadings of 0.01, 0.40 and 0.85 in each of two component orders. They compare phase and neutral-factor derivatives with centered differences and all four common-standard affinities with their native rows. In a 323.15 K film at loading 0.40, the equilibrium zero-drive flux was zero in both orders. A 1,500 Pa drive gave a CO₂ surface flux of 6.33 × 10⁻⁵ mol/(m² s). The first-cell MDEA and OH⁻ rates were 9.20 and 0.00536 mol/(m³ s), respectively. The reaction-off slab matched the differential two-resistance prediction to a relative error below 10⁻⁷. At 200 Pa drive, the accelerated finite-rate flux was within 0.11% of the four-reaction equilibrium flux. Water-inclusive elemental fluxes, omitted MDEAH⁺ balance, electroneutrality and current met the 10⁻⁶ criterion in each order.

The coupled MEA 3C column on the tracked #21 inputs reproduced 88.4886912311597% capture in six iterations on both source revisions. All solved states and evaluated film, column and boundary quantities were identical. The standalone MEA analytic, phase-property and 3C numerical results also had zero drift. The requested B0/B1 suites passed 67 tests, including 24 MDEA tests. The eNRTL suite used the checkout-portable archived-attempt fixture from main commit c05eb0ce. The additional assembly and configuration checks passed 86 tests. Final-mode integration qualified the pinned wheel. [Verification outputs](verification.json)
