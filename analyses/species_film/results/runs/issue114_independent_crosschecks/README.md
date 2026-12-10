# Issue 114 · Physical CO₂ solubility and wetted-wall cross-checks

Provisional PAS comes closer to Wong’s direct Raman physical CO₂ measurements at rich loading. For the 17 observations at loading ≥0.75 mol/mol MEA, the mean absolute relative error in fugacity divided by molecular CO₂ concentration falls from 74.6% for Fit A to 57.9% for PAS. Both models return ratios below every rich observation. The gap between models is small on Hartono’s N₂O analogy at loadings up to 0.50. Wong added sodium perchlorate as a Raman reference. The Engine mixtures here are aqueous MEA–CO₂–H₂O without the reference electrolyte, so the observed discrepancy includes an unquantified composition effect.

[Chart](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/comparison.png) · [Solubility scores](solubility_comparison.csv) · [Flux scores](flux_comparison.csv) · [Mesh checks](flux_mesh_check.csv) · [Source hashes and locators](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/inputs/sources.json) · [Engine and dataset identities](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/predictions/model_inputs.json)

## Physical CO₂ solubility

MARD is mean absolute relative deviation over the stated rows. The comparisons are conditional on each measurement’s reported temperature and analytical CO₂ loading.

| Source and basis | Observations | Fit A MARD | PAS MARD |
|---|---:|---:|---:|
| Hartono 30 mass%, unloaded, concentration | 7 | 35.6% | 35.6% |
| Hartono 30 mass%, unloaded, apparent mole fraction | 7 | 34.3% | 34.3% |
| Hartono 30 mass%, loaded, concentration | 16 | 70.5% | 69.9% |
| Hartono 30 mass%, loaded, apparent mole fraction | 16 | 71.4% | 70.7% |
| Hartono 6.2 mass%, unloaded, concentration | 6 | 4.8% | 4.7% |
| Hartono 6.2 mass%, loaded, concentration | 33 | 15.7% | 14.8% |
| Wong 30 mass%, all, fugacity/concentration | 29 | 69.9% | 56.6% |
| Wong 30 mass%, loading ≥0.75, fugacity/concentration | 17 | 74.6% | 57.9% |
| Wong 30 mass%, loading ≥0.75, observed gas fugacity | 17 | 69.6% | 59.1% |
| Wong 30 mass%, loading ≥0.75, molecular CO₂ concentration | 17 | 26.9% | 18.9% |

- **Hartono et al. (2014).** Tables 10 and 11 give measured \(k_{H,\mathrm{N_2O}}\) in kPa·m³/mol. SI Tables S1 and S2 give \(P_{\mathrm{N_2O}}\) in kPa and \(10^4x_{\mathrm{N_2O}}\). Join by analytical loading, temperature and printed observation order within a condition. The two 39.5 °C unloaded 30 mass% measurements both have a printed coefficient of 6.34 and distinct raw pairs. The 4.79 entry at 25.2 °C carries a superscript 10 for Browning and Weiland and has no counterpart in S2. Multiplying each experimental basis by \(\exp(240\,\mathrm K/T)/3.04\) gives the corresponding CO₂ analogy value from Versteeg and van Swaaij (1988), Eq. 6. The Engine calculates \(f/c\) at a trace molecular CO₂ composition on the equilibrated ionic background and \(H_x\) by multiplying \(f/c\) by the apparent molar density, using analytical feed moles per solution volume. Liquid total pressure is taken as 1 atm. Unloaded speciation uses a positive trace loading of \(10^{-8}\) mol/mol, and the molecular CO₂ trace input to the liquid EOS is \(10^{-10}\) mole fraction before normalization. Hartono reports an expanded coefficient uncertainty of ±0.03 kPa·m³/mol for N₂O, which excludes the uncertainty of the conversion to CO₂. [Transcribed rows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/inputs/hartono.csv) · [Hartono](https://doi.org/10.1021/je401081e) · [Versteeg and van Swaaij](https://doi.org/10.1021/je00051a011)
- **Wong et al. (2016).** Table 3 has 29 rows at loading 0.479–1.099. Eq. 9 divides CO₂ partial pressure in kPa by molecular CO₂ concentration in mol/L, yielding kPa·L/mol, numerically equal to Pa·m³/mol. The printed header gives kPa·mol/L. Division of the printed pressure by the printed concentration reproduces each coefficient within the precision of the printed inputs. Predictions use finite-pressure \(f_{\mathrm{CO_2}}/c_{\mathrm{CO_2}}\) in the Engine liquid at the reported loading and pressure. The observed \(P_{\mathrm{eq}}/C\) is multiplied by the pinned Engine pure-CO₂ vapor fugacity coefficient. Both the pressure and fugacity bases are retained, along with modeled concentration and equilibrium liquid fugacity. The pure gas approximation follows the experimental CO₂ charge. Salt-free models omit the reported 0.517 mol/kg sodium perchlorate internal reference (§2.2). This is a conditional liquid-property evaluation, without imposing equality with the vapor fugacity. [Transcribed rows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/inputs/wong.csv) · [Wong](https://doi.org/10.1016/j.jngse.2016.10.029)

The chart offsets each model by ±0.003 mol/mol on the two solubility panels to show overlapping points. Temperatures outside the Engine parameter documents’ 313.15–353.15 K reported working interval are extrapolations. At 30 mass%, the Hartono mismatch increases with loading on both bases.

## Wetted-wall flux

On the 55 loaded 5 M rows, the Dugas factors reduce MARD in both models. Absolute flux RMSE increases from 1.95 to 2.83 mmol·m⁻²·s⁻¹ for Fit A and from 1.96 to 2.73 mmol·m⁻²·s⁻¹ for PAS. On the 15 consistent 1 M rows, both scaled models increase both errors. The preferred rate setting therefore depends on whether the objective weights relative errors or absolute flux. The table reports MARD.

| Luo WWC subset | Source rows | Fit A 0.5902× | Fit A 1× | PAS 0.6430× | PAS 1× |
|---|---:|---:|---:|---:|---:|
| 1 M, unloaded | 15 | 16.5% | 7.7% | 14.2% | 7.6% |
| 5 M, all loadings | 72 | 20.2% | 20.2% | 18.3% | 17.9% |
| 5 M, loaded | 55 | 19.9% | 24.1% | 18.2% | 21.1% |
| 1 M, loaded, inconsistent source rows | 40 | 54.2% | 50.5% | 54.2% | 51.3% |

The 1 M table contains 55 rows. All 40 loaded rows violate the source’s \(N_{\mathrm{CO_2}}=K_G \,\mathrm{LMPD}\) identity beyond the rounding of the three printed columns. For instance, Table 1 row 16 reports flux 18.15 mmol·m⁻²·s⁻¹, \(K_G=1.28\) mmol·m⁻²·s⁻¹·kPa⁻¹ and LMPD 0.87 kPa, whose product is 1.11 mmol·m⁻²·s⁻¹. The reported flux also exceeds the gas-only upper bound of about 6.2 mmol·m⁻²·s⁻¹ implied by the printed gas coefficient and pressure. All 15 unloaded 1 M, all 72 WWC 5 M and all 100 SDC observations are consistent with Eq. 5 to the printed rounding. The 40 conflicting rows and their predictions are retained with a source quality flag and a diagnostic score. The 100 SDC rows include their reported \(k_l\) and \(k_g\) and are outside the WWC comparison. Their contact area was unverified. [Transcribed rows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/inputs/luo.csv) · [Luo et al. (2015)](https://doi.org/10.1016/j.ces.2014.10.013)

The OOXML supplement provides \(10^5 k_l\) and \(10^2 k_g\) in m/s. The film gas conductance is \(k_g/(RT)\) in mol·m⁻²·s⁻¹·Pa⁻¹, using the SI value of \(k_g\). Inverting Luo’s Eq. 9 from the published \(K_G,H,D,k_g\) reproduces the 5 M WWC table’s \(k_{\mathrm{obs}}\) within 2.6% across all 72 rows. This also identifies the Henry column’s numerical scale as \(10^{-3}H_{\mathrm{Pa\,m^3/mol}}\) despite the printed unit label. Luo’s Table 2 flux identity identifies the printed LMPCO2 column as the log-mean driving force. The film uses its sum with LMP*CO2 as a representative gas partial pressure, and evaluates the gas film against each model’s own interfacial fugacity and bulk state. The source provides no individual gas-endpoint pressures. This compares a film at the representative pressure with the apparatus mean flux. Luo §3.1 reports atmospheric operation. The WWC’s total contact area is 0.0017 m², including the collector annulus. [Luo et al. (2012), §3.1](https://doi.org/10.1016/j.ces.2012.07.001) · [Full-text copy](https://www.academia.edu/118463881/Comparative_kinetics_of_carbon_dioxide_absorption_in_unloaded_aqueous_monoethanolamine_solutions_using_wetted_wall_and_string_of_discs_columns)

Molarities refer to prepared aqueous MEA. The model converts them to molality using Luo’s unloaded density correlations (Eqs. 15–16) at an assumed reference of 25 °C. This gives approximately 1.065 and 7.074 mol/kg water, respectively. Both arms use the same composition and inputs, including row-level \(k_l\), the native-equilibrium bulk liquid, the default species diffusivities and the original #114 finite-rate model. Rate settings multiply the forward kinetic coefficients without shifting the equilibrium constants. Putta et al. (2016), §2 and §4.2, used the Luo WWC flux data to fit the inherited F1 and F2 coefficients. These are apparatus replays and tests of transfer of the later Dugas rate scaling. [Putta et al.](https://doi.org/10.1016/j.ijggc.2016.08.009)

| Conway et al. (2015), 40 °C | Rows | Fit A | PAS |
|---|---:|---|---|
| Standalone MEA in SI Table S2 | 0 | No score | No score |
| MEA blends in SI Table S2 (complete pairs) | 194 | Outside the model basis | Outside the model basis |

Conway’s 194 complete Table S2 flux rows (plus one incomplete source row at 953 Pa with a blank flux cell on PDF p. 5) all contain a second amine (AMP, DMEA or DEEA). Table S3 gives calculated standalone 4, 5 and 6 M MEA capacity metrics. The main text (§3.2.2.2, Fig. 6) gives standalone MEA overall \(K_G\) at 0.1 loading, without its underlying flux/pressure pairs. Section 2.2 gives height 8.21 cm and diameter 1.27 cm, implying 0.003276 m² cylindrical wetted area. The paper treats the gas resistance as negligible based on separate SO₂ measurements. Numeric standalone \(k_g\) and physical \(k_l\) were unverified. [Transcribed blend rows](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/inputs/conway_s2_blends.csv) · [Conway](https://doi.org/10.1016/j.ces.2014.12.053)

## Numerical checks and replay

The same FilmCases and FilmSolve residuals are used on all 127 WWC records. In nearly carbon-free bulk, scaling the species balances by the corresponding bulk flux makes the carbon scales vanish even when the surface absorbs substantial CO₂. The study solver instead limits the Newton weights using the row’s observed flux and gas-side flux scale. It retains both original and reweighted residuals, gas-boundary mismatch, charge/current checks and dimensional element-flux defects. For the 32 unloaded observations the native log chart uses continuation through loadings 0.05, \(10^{-3}\), \(10^{-4}\) and \(10^{-5}\), preserving the previous surface-side composition profile at each step. All 508 terminal calculations and 384 intermediate trace-continuation calculations met the reweighted Newton target. The maximum terminal reweighted residual was 9.9 × 10⁻⁹, the largest gas-balance defect was 4.3 × 10⁻¹⁰ mol·m⁻²·s⁻¹, and the largest water-inclusive elemental flux defect was 1.0 × 10⁻⁸ mol·m⁻²·s⁻¹. The largest original residual was approximately 7.3 × 10³ at a trace loading, where the denominator is the dilute bulk CO₂ flux scale. The maximum change from 10⁻⁴ to 10⁻⁵ loading was 0.047% of measured flux. Across five representative WWC rows and four arms, 24 to 48 film cells changed predictions by at most 1.23% of measured flux. The largest relative change occurred in the 0.47 mmol·m⁻²·s⁻¹ row and was 0.0058 mmol·m⁻²·s⁻¹ in absolute flux.

A first partial run incorrectly transcribed the terms multiplying α in the unloaded density calculation. The source equation check exposed the error. The [density transcription probe](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/diagnostics/density_transcription_probe) retains partial results on that mismatched solvent basis. The first test run detected a direct Engine import in the study script. The final script uses the existing thermodynamics code for the Engine gas constant and pure-CO₂ gas state. [Initial test output](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/diagnostics/pytest_before_import_fix.log.gz)

Reproduce from the repository root in the frozen environment. The four 24-cell arms can run in parallel with one thread each. The CLI sets a 12 s Newton budget and a 65 s total case budget. The extraction script requires exact copies of the local sources, or matching files under the alternate storage flags. The retained CSV inputs suffice for model replay.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=analyses/species_film/results/runs/issue114_independent_crosschecks
timeout 30 uv run --frozen python "$run/extract.py"
timeout 30 uv run --frozen python "$run/evaluate.py" provenance
for model in fit_a pas; do
    timeout 95 uv run --frozen python "$run/evaluate.py" properties --model "$model"
done
for model in fit_a pas; do
    rate=0.5902
    if [ "$model" = pas ]; then rate=0.6430; fi
    for multiplier in 1 "$rate"; do
        timeout 1020 uv run --frozen python "$run/evaluate.py" flux --model "$model" --rate "$multiplier"
        timeout 130 uv run --frozen python "$run/evaluate.py" flux --model "$model" --rate "$multiplier" --cells 48 \
            --rows L-T1-003 L-T2-013 L-T2-036 L-T2-066 L-T2-072
    done
done
timeout 30 uv run --frozen python "$run/summarize.py"
```

Final Engine integration passed and the targeted tests returned 7 passed. Logs are retained in [engine_integration.log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/engine_integration.log) and [pytest.log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_independent_crosschecks/pytest.log). The bulk solves use MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
