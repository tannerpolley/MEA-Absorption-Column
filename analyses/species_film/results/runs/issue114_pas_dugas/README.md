# Issue 114 · Provisional PAS on the Dugas film and Case 3C

This study uses the corrected [#111 Dugas calibration](../transport_basis/dugas_slope/) and the reported fit-A reference `MEA_A_196faf11`. PAS is the selected provisional endpoint from [Amine-Thermodynamics #450](https://github.com/tannerpolley/Amine-Thermodynamics/issues/450). Both film arms use ePC-SAFT Engine `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, the absorber's pinned wheel. The upstream fit used Engine `c8867574c4d1dc4f9f35ff9f2186a13c3208c1d3`. The [provenance receipt](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/provenance.json) records both the downstream wheel checksum and the source CSV and fit-chart checksums.

The selected CSV rows supply 11 fitted coordinates. Each of the two ion diameter coordinates sets its segment, Debye–Hückel and Born diameters directly and its packing diameter at 0.88 of the fitted diameter, as specified by the upstream chart. The 11 coordinates map to 17 coefficient targets, of which 16 change. All other parameter magnitudes, reaction equations and reference inputs retain the fit-A values. The candidate is in [MEA_PAS_provisional_unadopted](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/MEA_PAS_provisional_unadopted). The PAS transport declaration updates the bound thermodynamics path and checksum, with the physical transport declarations preserved.

## Common comparison basis

The Dugas comparison uses the 48 wet inlet settings at 40 and 60 °C in Appendix C for 7 mol MEA/kg water. Each temperature has training loadings 0.252, 0.351 and 0.432 mol CO₂/mol MEA and an entire holdout at 0.496. The stationary-frame, 24-cell finite-rate film uses the 16 rate samples from #111, Dugas's product liquid-transfer coefficient as the film-thickness proxy, the original wet-gas balance with zero surface water flux, and the loaded MD ionic diffusivities. As in #111, the profile uses seven pressure solves per group and rate, and the frozen predictions use the full inlet/outlet set plus the thermodynamic zero. The fit minimizes the mean squared relative slope error across the six training groups. Leave-one-group-out (LOGO) optima use the original ⅓–3 interval. The group optima are slope matches interpolated on the log-rate axis, with the closest sampled point reported when the profile never crosses the measured slope.

The Case 3C check uses the corrected #111 request at 33 axial nodes and 96 film cells with the wet inlet and solved-state hydraulic density. PAS uses a matched PAS reduced-film seed. The two PAS runs use the refitted rate and the fixed 0.5902× reference rate. For fit A, the retained 33→65 refinement changed capture by 0.0049 percentage points and the maximum temperature tap by 0.019 K, establishing the 0.01-point scale for fit A. PAS was evaluated on the common 33-node, 96-cell grid; its 33→65 mesh sensitivity was not measured.

## Retained results

[Fit and LOGO results](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/dugas_summary.json) · [Group metrics](dugas_groups.csv) · [All 48 matched predictions per arm](dugas_predictions.csv) · [Case 3C results](case_3c.csv)

| Slope-only metric | Fit A | Provisional PAS |
|---|---:|---:|
| Global multiplier | 0.5902× | 0.6430× |
| LOGO range | 0.5137–0.6964× | 0.5628–0.7557× |

| Loading (mol/mol) | Fit A at 40 °C | PAS at 40 °C | Fit A at 60 °C | PAS at 60 °C |
|---|---:|---:|---:|---:|
| 0.252 | 1.849× | 1.842× | 0.791× | 0.822× |
| 0.351 | 0.550× | 0.557× | 0.522× | 0.582× |
| 0.432 | 0.357× | 0.390× | 0.605× | 0.909× |
| 0.496 (holdout diagnostic) | 0.347× | 0.564× | 30× sampled limit | 30× sampled limit |

At 40 °C the range between the lowest and highest training loadings shrinks by only 3%. At 60 °C and loading 0.496, the slope remains 35.4% (fit A) and 38.1% (PAS) below the measured value even at 30×.

| Frozen 60 °C / 0.496 holdout metric | Fit A | Provisional PAS |
|---|---:|---:|
| Slope error | −45.0% | −48.6% |
| Flux RMSE (mmol m⁻² s⁻¹) | 2.011 | 1.995 |
| Flux RMSE / measured RMS | 50.4% | 50.1% |
| Bulk zero-flux pressure (kPa) | 7.289 | 10.309 |
| Bulk p* error against the tabulated 16.157 kPa | −54.9% | −36.2% |
| Six-point linear zero crossing (kPa) | 9.367 | 13.658 |

The six-point linear fit to measured flux crosses zero at 16.161 kPa. The model's bulk thermodynamic zero and the fitted zero crossing differ because the six model fluxes are nonlinear in inlet pressure. PAS gives the observed desorption sign at 7.690 kPa. At 15.381 kPa both arms predict absorption while the measured flux remains negative. At the highest pressure (38.452 kPa), the measured 6.750 mmol m⁻² s⁻¹ compares with 4.065 for fit A (−39.8%) and 3.173 for PAS (−53.0%). The [matched figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/dugas_comparison.png) shows those pressure-dependent errors.

Each arm completed 896 profile and 102 frozen pressure solves. Both stayed below the #111 scaled residual and conservation limit of 10⁻⁶. The corrected PAS maximum residual is 1.16 × 10⁻⁸, and its largest scaled elemental flux defect is below 10⁻⁸. The [bulk pressure probe](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/bulk_pressure_probe.json) evaluates the two rich states at the Dugas apparatus pressure and at the upstream total bubble-point pressure. At the latter pressure, the PAS fugacities are within 0.1% of the upstream partial pressures.

| Case 3C at 33 axial nodes / 96 film cells | Rate multiplier | Capture | Error vs. 89.50% measured | Change vs. fit A |
|---|---:|---:|---:|---:|
| Fit A, replay | 0.5902× | 88.49% | −1.01 pp | — |
| PAS, refitted rate | 0.6430× | 85.41% | −4.09 pp | −3.08 pp |
| PAS, fixed rate | 0.5902× | 85.10% | −4.40 pp | −3.39 pp |

The refit recovers 0.31 points relative to PAS at the fixed rate. The remaining 3.08-point capture deficit versus fit A is much larger than the retained fit-A mesh effect. All three species-film runs passed the original-equation and film-conservation checks. The maximum column scaled residual was 3.18 × 10⁻⁸. The largest scaled film defect was 3.75 × 10⁻⁹ against the 10⁻⁶ limit. The Case 3C CSV includes the PAS reduced-film seed and links to the full attempt records.

The upstream calculation retains three interactions on parameter bounds. Its gradient target and phase-stability checks are open. The Dugas holdouts and Case 3C are predictions conditional on the respective thermodynamics and fitted film rate. The study awaits independent review and investigator promotion.

## Puxty and Hartono readiness

- **Puxty wetted wall.** The [reversible kinetics inventory](../../../../nccc_validation/inputs/issue41_reversible_kinetics.json) predeclares the Puxty WWC as a validation dataset and records an aggregate AARD only. A matched run needs row-level absorption rates, liquid state, gas driving conditions and apparatus or transfer inputs, with measurement intervals if available. The species-film wetted-wall runner reads Dugas's table schema.
- **Hartono N₂O solubility.** The [transport inventory](../../../../nccc_validation/inputs/issue35_transport.json) retains Hartono density and viscosity, and the [film transport declaration](../../../../nccc_validation/inputs/issue42_film_transport.json) records the separate incomplete N₂O diffusivity chain. Neither inspected directory has Hartono N₂O solubility rows or a source-qualified correlation with a stated Henry convention, temperature, MEA concentration and CO₂ loading basis. A cross-check needs those observations and an explicit N₂O-to-CO₂ solubility comparison basis.

## Replay

Run from the repository root. Copy the four Python scripts to a new sibling run directory for a fresh replay.

Render the retained calibration and holdout curves with
`uv run --frozen python analyses/species_film/scripts/issue114_pas_dugas/plot.py`.
Run the original campaign commands below from the
[archive checkout](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=analyses/species_film/results/runs/issue114_pas_dugas_replay
upstream=/path/to/Amine-Thermodynamics
source="$upstream/analyses/amines/results/prototype/mea-rich-stripper"
chart="$upstream/analyses/amines/results/move/mea/reported/fit/A.json.gz"
timeout 45 uv run --frozen python "$run/run.py" prepare "$source/parameters.csv" "$chart"
for group in {0..7}; do
    timeout 360 uv run --frozen python "$run/run.py" profile "$group" >"$run/profile_$group.log" 2>&1
done
timeout 45 uv run --frozen python "$run/run.py" fit
for group in {0..7}; do
    timeout 120 uv run --frozen python "$run/run.py" bounded "$group" >"$run/bounded_$group.log" 2>&1
done
for case_run in pas_reduced fit_a pas_fixed pas_refit; do
    timeout 600 uv run --frozen python "$run/run.py" column "$case_run" >"$run/$case_run.log" 2>&1
done
timeout 45 uv run --frozen python "$run/probe_bulk.py" build/engine-wheels/main-10b6a05*/*.whl "$source/dugas-speciation.csv" "$run/bulk_pressure_probe.json"
uv run --frozen python "$run/summarize.py"
uv run --frozen python "$run/plot.py"
```

The fit-A replay reused the retained reduced-film state after checking the dependency hashes and relocating the archived paths to this worktree. The first replay was refused at the seed check, before any new profile was computed. That attempt and its diagnostic are retained with the column results.

The raw Dugas group and Newton-solve records are in [pas_dugas](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/pas_dugas). The raw group files preserve the earlier runner's schema key `fit_a_equilibrium_fugacity_pa`, which holds the fugacity of the dataset used for that run. The matched table calls it `bulk_zero_flux_pa`. The archived [first transfer](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/diagnostic_incomplete_chart) applied both ion diameters only to their primary coefficient. At 40 °C and loading 0.496 it gave 415 Pa bulk fugacity and left 17 pressure solves above the scaled residual limit in the interrupted profile, with a maximum residual of 23.2 at 2× and 4,928 Pa. The full chart transfer gives 2,070 Pa and isolates the error to the omitted linked coefficients. The diagnostic tree preserves the original output paths as recorded at execution. Its fixed-rate column attempt was stopped during setup after the missing links were identified. It contains no solved column profile.

The [final Engine integration check](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/engine_integration.log) passed with the pinned non-editable wheel, and the [focused pytest run](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_dugas/pytest.log) passed all 93 tests. An independent parameter-record comparison verified the 17 targets and exact equality of all other parameter content, the reaction data apart from the binding checksum, and the calorics. It also verified that only the two thermodynamics binding fields differ in the transport declaration.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
