# Puxty et al. (2010) MEA wetted-wall cross-check · #114

On the reconstructed apparatus basis, all four species-film arms underpredict all ten reported overall CO₂ mass-transfer coefficients. The Dugas multipliers increase MARD and RMSE for both parameter sets. Unscaled Fit A gives 30.7% MARD and provisional PAS gives 32.4%. The difference between parameter sets is small compared with the common underprediction.

[Table 2 transcription](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_puxty2010/inputs/puxty.csv) · [Source and apparatus provenance](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_puxty2010/inputs/sources.json) · [Comparison plot](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_puxty2010/comparison.png) · [All scores](kg_comparison.csv) · [Sensitivity checks](kg_checks.csv) · [Engine and parameter identities](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_puxty2010/predictions/model_inputs.json)

## Observations and scope

Puxty, Rowland and Attalla tabulate five CO₂ loadings at each of 313 and 333 K for standalone 5 mol/L aqueous MEA, described as 30 mass% in §2.3. All ten slopes \(K_G\), their one-standard-deviation uncertainties and intercepts \(b\) were transcribed at printed precision from Table 2 (article p. 919, PDF p. 5). The rendered table was checked against PDF text and Fig. 7. The black series in Fig. 7 repeat the tabulated results, and the gray series are from Dugas and Rochelle. Table 2, §2.3, §3.1 and the conclusion establish the two temperatures. The abstract's 303/313 K conflicts with those sections. Zotero item X7BCITIK owns the full-text attachment HVBHAUTB. EJ54ZPKR is a duplicate DOI record with no attachments. [Puxty et al.](https://doi.org/10.1016/j.ces.2009.09.042)

Equation (7) fits \(N=K_G P_{\mathrm{CO_2}}+b\), with \(P_{\mathrm{CO_2}}\) the log mean of inlet and outlet partial pressures. The six inlet settings are reported as 0, 4, 8, 12, 16 and 20 kPa. The individual standalone-MEA flux/pressure pairs, numerical gas film coefficient, physical liquid coefficient and gas-flow reference state are unavailable. Fig. 5 shows a pressure sweep for ammonia. The comparison scores the ten published slopes against model-fitted slopes. The sweep CSVs retain simulated endpoints and fluxes, alongside the value of the published regression line at each simulated pressure. The zero \(-b/K_G\) is a fitted crossing. At 313 K and loading 0.10 the positive printed intercept gives a negative zero of −0.068 kPa.

The additional unloaded 5 M experiment at 283 K (§3.2, article p. 921) gives only \(k_2=2634\ \mathrm{L\,mol^{-1}\,s^{-1}}\) inferred using aqueous CO₂ solubility and diffusivity. Substitution into Eq. (4) with Eqs. (8)–(9) and 5 mol/L MEA gives an implied pseudo-first-order conductance of \(1.76\ \mathrm{mmol\,m^{-2}\,s^{-1}\,kPa^{-1}}\). The measured regression and its pressure range are unavailable for that condition, so it has no \(K_G\) score. All ten Table 2 rows are scored.

## Conditional apparatus and species film

- **Reported basis.** Effective wetted height 8.21 cm, wetted tube diameter 1.27 cm and annulus outer diameter 2.54 cm give a cylindrical area of 0.003276 m². Liquid recirculates at 220 mL/min. The gas flow is 5 L/min at atmospheric pressure (§§2.1–2.3). Set pressure to 101325 Pa and hold the liquid state fixed through each sweep. Use the reported unloaded mass fraction to set MEA molality to approximately 7.02 mol/kg water for both datasets. The two temperatures are used as printed. The 313 K condition is 0.15 K below the parameter documents’ working interval, inside the ±1 K thermocouple accuracy.
- **Gas transport.** Treat 5 L/min as reactor volumetric flow and nominal inlet pressures as wet gas values. Use a binary CO₂–N₂ Fuller diffusivity \(D_g\) and the Pacheco annulus correlation \(Sh=1.075(U_gd_h^2/(D_g h))^{0.85}\), where \(d_h\) is the difference in annulus diameters, \(h\) is wetted height and \(U_g\) is the superficial annular velocity. The pressure-based gas conductance is \(k_g=Sh\,D_g/(d_hRT)\). This gives \(k_g=8.30\)–\(8.68\ \mathrm{mmol\,m^{-2}\,s^{-1}\,kPa^{-1}}\). The apparatus coefficients from this correlation are estimates. Despite the paper's qualitative assessment of gas resistance, the reconstructed \(K_G/k_g\) reaches 0.44 at 333 K and zero loading. The gas-flow reference sensitivity below checks one source of variation in the reconstruction. [Pacheco et al., Eq. (35)](https://doi.org/10.1016/S0009-2509(00)00104-4)
- **Liquid transport.** Use the same laminar film estimate for all arms at a condition. With liquid volumetric flow per wetted perimeter \(q\), the hydraulic thickness is \(\delta=(3\mu q/(\rho g))^{1/3}\), the interfacial residence time is \(\tau=h/(1.5q/\delta)\), and the short-contact Pigford result is \(k_l=2\sqrt{D_l/(\pi\tau)}\). Use Fit A bulk density, the repository MEA viscosity correlation and the #114 molecular CO₂ diffusivity for these shared estimates. The penetration parameter \(D_l\tau/\delta^2\) is 0.00040–0.0042, within the short-contact range \(\lt0.01\). The resulting \(k_l\) is \(3.8\times10^{-5}\)–\(1.2\times10^{-4}\ \mathrm{m\,s^{-1}}\). The species-film thickness uses \(D_l/k_l\) as in #114. [Dugas, §3.2.2.2, Eqs. (3.7), (3.11)–(3.15)](https://sites.utexas.edu/rochelle/wp-content/uploads/sites/3310/2015/02/Dugas-2009-Carbon-Dioxide-Absorption-Desorption-and-Diffusion-in-Aqueous-Piperazine-and-Monoethanolamine.pdf)
- **Prediction.** Reuse the [Luo #114 film](../issue114_independent_crosschecks/README.md) with the native-equilibrium bulk liquid, 24 graded cells, default mobilities, unchanged equilibrium constants, and forward-rate multipliers of 1×, Fit A 0.5902× and PAS 0.6430×. Unloaded bulk uses the existing trace-loading continuation through 0.05, \(10^{-3}\), \(10^{-4}\) and \(10^{-5}\) mol/mol. The local boundary is \(N=k_g(P_{\mathrm{CO_2}}-f_{\mathrm{CO_2},i})\), with gas partial pressure used on the ideal gas basis. The axial gas balance integrates \(dn_{\mathrm{CO_2}}/d(z/h)=-A N\) with fixed non-CO₂ molar flow and a shape-preserving interpolation of the film flux on an 11-point 0–20 kPa grid. Fit Eq. (7) to the six predicted mean fluxes and predicted log-mean partial pressures. At a zero inlet partial pressure the log-mean uses its zero-endpoint limit. The coefficients use the published units, with \(1\ \mathrm{mmol\,m^{-2}\,s^{-1}\,kPa^{-1}}=10^{-6}\ \mathrm{mol\,m^{-2}\,s^{-1}\,Pa^{-1}}\).

The source data set the liquid conditions, geometry and nominal pressure sweep. The transport estimates and unknown gas-flow basis make the resulting comparison conditional. The reconstruction uses prior parameter values and transport correlations.

## Scores and checks

MARD is the mean absolute relative slope error. RMSE and signed mean error (prediction minus observation) are in mmol·m⁻²·s⁻¹·kPa⁻¹. Each arm scores ten regressions.

| Arm | MARD | RMSE | Signed bias | Scored | Terminal film solves |
|---|---:|---:|---:|---:|---:|
| Fit A 1× | 30.7% | 0.583 | −0.524 | 10/10 | 110/110 |
| Fit A 0.5902× | 37.8% | 0.775 | −0.688 | 10/10 | 110/110 |
| PAS 1× | 32.4% | 0.596 | −0.539 | 10/10 | 110/110 |
| PAS 0.6430× | 38.4% | 0.755 | −0.676 | 10/10 | 110/110 |

| Subset | Rows | Fit A 1× MARD | Fit A 0.5902× | PAS 1× | PAS 0.6430× |
|---|---:|---:|---:|---:|---:|
| 313 K | 5 | 33.5% | 40.3% | 34.7% | 40.5% |
| 333 K | 5 | 27.9% | 35.3% | 30.1% | 36.3% |
| Loading 0 | 2 | 24.7% | 35.6% | 24.9% | 33.9% |
| Loading 0.10 | 2 | 20.8% | 31.5% | 21.1% | 30.0% |
| Loading 0.25 | 2 | 28.2% | 35.5% | 28.9% | 35.0% |
| Loading 0.40 | 2 | 48.9% | 51.3% | 51.2% | 53.1% |
| Loading 0.50 | 2 | 30.7% | 35.0% | 36.1% | 39.9% |

Both models reproduce the direction of change with temperature and loading. The biggest relative miss for every arm is loading 0.40. At 313 K the 1× predictions are 0.553 (Fit A) and 0.536 (PAS) against \(1.20\pm0.02\) published. At 333 K and loading 0.50, PAS 1× moves the fitted regression zero closer to the observed 14.86 kPa (12.89 kPa versus 10.02 kPa for Fit A) while moving the slope farther from the observed value. The comparison combines thermodynamic, kinetic and apparatus effects. The chart offsets model markers by at most 0.01 mol/mol for legibility.

The primary runs met the #114 reweighted Newton target on all 440 terminal and 264 intermediate solves. The largest terminal reweighted residual was \(9.8\times10^{-9}\), with a maximum gas-balance defect of \(1.7\times10^{-9}\) and water-inclusive element-flux defect of \(6.0\times10^{-9}\ \mathrm{mol\,m^{-2}\,s^{-1}}\). The last unloaded continuation step changed flux by at most \(0.013\ \mathrm{mmol\,m^{-2}\,s^{-1}}\). Coarsening the pressure interpolation grid from 2 to 4 kPa changed the fitted slope by at most 0.074% of the corresponding observation. Treating 5 L/min as referenced to 273.15 K at 1 atm changed slopes by at most 2.5% of the observed slope across the 333 K loading 0 and 0.40 checks. All resulting slopes remained below the observations.

Across three representative conditions and all four arms, doubling the film grid from 24 to 48 cells changed the slope by at most 0.24% of the observation. All 12 mesh checks completed. The first four unloaded 48-cell attempts reached the 65 s condition limit in the final \(10^{-5}\) loading stage during Jacobian evaluation. They had already converged 36–37 of 44 pressure-by-continuation solves, and the last retained material residuals were at most \(5.1\times10^{-9}\). Keeping the same per-solve budget and allocating 110 s for the condition let all four retries finish in 88–90 s.

Bulk equilibria use the pinned Engine and record `linear_solver=ma57`. The species-film Newton corrections use SciPy sparse solves. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Replay

From the repository root, prepare the pinned wheel and frozen environment with `bash scripts/setup_environment.sh`. The retained transcription supplies the published targets. Use the following commands for the primary runs, both transport and mesh checks, and the report inputs. The source slope only sets a Newton residual scale when needed. Each Newton solve uses a 12 s budget and each condition a 65 s wall limit, with a 110 s condition limit for the diagnosed 48-cell repeat.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=analyses/species_film/results/runs/issue114_puxty2010
uv run --frozen python "$run/puxty_wwc.py" --provenance
for model in fit_a pas; do
    for rate in unscaled scaled; do
        flags=()
        if [ "$rate" = scaled ]; then flags+=(--scaled); fi
        timeout 690 uv run --frozen python "$run/puxty_wwc.py" --model "$model" "${flags[@]}"
        timeout 210 uv run --frozen python "$run/puxty_wwc.py" --model "$model" "${flags[@]}" \
            --cells 48 --rows P-T2-313-40 P-T2-333-00 P-T2-333-50
        timeout 120 uv run --frozen python "$run/puxty_wwc.py" --model "$model" "${flags[@]}" \
            --cells 48 --row-wall-limit 110 --rows P-T2-333-00 --output "$run/predictions/mesh_retry"
        timeout 150 uv run --frozen python "$run/puxty_wwc.py" --model "$model" "${flags[@]}" \
            --gas-flow-basis standard --rows P-T2-333-00 P-T2-333-40
    done
done
uv run --frozen python "$run/summarize.py"
uv run --frozen pytest -q tests/test_epcsaft_contract.py tests/test_seven_state_invariants.py "$run/test_puxty_wwc.py"
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```

The contract final check passed, as did all 25 requested and focused regression tests. An isolated replay of PAS 0.6430× at 333 K and loading 0.50 reproduced its slope CSV row byte for byte. Regenerating the plot and summary CSVs from the compressed logs also reproduced their hashes. The [prediction files](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_puxty2010/predictions) retain every Table 2 condition and each computed pressure point, diagnostic and wall stop. The comparison awaits independent scientific review and investigator promotion.
