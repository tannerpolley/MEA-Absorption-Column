## Carbon-capture motivation restored — 2026-09-03

The abstract and Introduction again open with the emissions-reduction purpose of post-combustion capture before introducing MEA and the absorber-model question. The earlier flattened manuscript abstract supplied the power/industrial capture framing; the revised archive supplied MEA's reference-process role. Retained bibliographic abstracts for Harun2012a, Freguia2003, Mores2012 and Rodriguez2014 support combustion-emission reduction, MEA absorption, regeneration energy, and operating-condition effects. No contemporary deployment statistics or new literature claims were added.

The argument now proceeds from emissions reduction to solvent-based capture, separation/energy/operating needs, coupled absorber physics, the named literature review, and the controlled thermodynamic/film/numerical studies. The abstract closing sentence and Introduction closing bridge return those comparisons to capture-model selection and design. All prior citations and technical study scope are preserved; no results or completion scores change.

---

## Scoped supporting result insertion — 2026-09-03

The investigator authorized the two specifically recommended additions: the retained constructed isothermal Henry/eNRTL comparison and the local derivative-assembly verification. This selection uses the result files listed below directly; it does not adopt the producer notebook as a whole, its evolving ePC-SAFT attempts, or a new runtime/parameter set.

The isothermal result uses the 33-point initial-mesh entries (Henry 98.86120750035371%, eNRTL 96.73351866554502%) and the unchanged retained vector figure. Methods records both complete feeds, geometry, temperature and numerical settings. Figure labels and the primary missing-result markers are preserved. The plotted legacy-C3 label denotes this constructed control, not published Case 3C validation. The eNRTL parameter SHA-256 remains f8ed209c4e69da4a2da124d12238700284b7fdd7a80a0ceed4c0e1de8836ffdb; the JSON retains source-code and dependency identities.

The node result comes from test_full_native_column_node_jacobian, reported in the H² verification checkpoint: Engine 3375eadf58e32130d1556873879c18c73b36551c, wheel SHA-256 e1ccaf93b9e96b3e980b3db72535376dd4eece008f6015147d67ff6303b1f6a7. It is a synthetic local check, not the current installed Engine or a solved axial column. The inspected test defines the state, direction, step and denominator scale; no test or model was rerun.

The local submission supplement `supplementary/supporting-results.zip` preserves the supporting inputs/results, hash-verified eNRTL source model and calibrated parameters, and the synthetic derivative-check definition and errors. Its SHA-256 is `8ca8d87007347d518e98560fde59c1fa11b9cecc4218f17ddb2a2e74bfac8b80`. The broader primary-comparison input obligations remain open.

Retained source identities at insertion:

- `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column/analyses/enrtl_comparison/inputs/comparison_inputs.json` — SHA-256 `6b560f077608c3b8e335df32fa3ebf63dd20966f560c9f6d3602117268730668`.
- `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column/analyses/enrtl_comparison/results/henry/column_results.json` — SHA-256 `891cf9a37a901a3e44dd7744505c0a6172842a024d72d7197674f4104d5301cb`.
- `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column/analyses/enrtl_comparison/results/enrtl_baseline/column_results.json` — SHA-256 `5874b3c97873d03b9e8314053d7ba06ab4a4e3e55cad42890dc8336c85b81b77`.
- `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column/analyses/enrtl_comparison/figures/column_profiles/output/column_profiles.pdf` — SHA-256 `51a0c2e8b56592d21c3e96e4711ed00fc1c32e8864c4aa8ed43677c759b6a574`.
- `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column/analyses/enrtl_comparison/figures/column_profiles/output/column_profiles.csv` — SHA-256 `9a9dda9989bc3febe6fac05df68c515d011552d0eeab181f44ef5b37ee16e375`.
- `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column/analyses/enrtl_comparison/figures/column_profiles/output/sources.json` — SHA-256 `34b9dafde507043d4ec236727d71d8a88f7b027bc215a0cb11440813121d92cf`.
- `/home/tnnrpolley21/.codex/worktrees/6c99/MEA-Absorption-Column/docs/coordination/casadi_implementation_handoff.md` — SHA-256 `0f5ef3dd5d0142eac0c73660009e91377f8aa9ef753ba20c92d71c4552eca4ae`.
- `/home/tnnrpolley21/.codex/worktrees/6c99/MEA-Absorption-Column/tests/test_coupled_column.py` — SHA-256 `76459f6f927652b2eea655c45afca55d8ea1e10519f1b8ba42b466dc87d397cf`.

---

## Literature synthesis and comparison scope — 2026-09-03

The Introduction preserves all 21 citation keys from the archived post-March revised Introduction and retains the Gaspar2015 addition. Morgan2018a now explicitly supports NCCC multi-case evaluation alongside Morgan2020; Morgan2018 remains identified as the MEA-4 experimental-design report. The named Literature review separates rate-based evaluation, thermodynamic descriptions, and reactive-transfer/numerical comparisons. Source-specific synthesis reuses the archived literature and the abstracts retained in the read-only bibliography: Zhang2011 combines VLE, caloric and speciation inputs; Baygi2015 concerns PC-SAFT/MEA association choices; Najafloo2018 concerns SAFT-HR/MEA; Cleeton2020 and Bulow2021a concern MDEA/aqueous sour-gas solvent systems; Gaspar2015 concerns a reversible enhancement-factor treatment. These are thermodynamic or method studies, not evidence that this column has been validated.

NCCC capture and axial-temperature evaluation is explicit in the study scope, without reusing historical result counts or numerical outcomes. The original controlled absorber-comparison question connects the added parameter and film studies to the operating response. Results order is unchanged.

The nine-species statement now applies specifically to the ePC-SAFT bulk liquid and equilibrium-manifold film. Comparators retain their own declared species and reaction descriptions on common analytical feed bases. The current six-species eNRTL input record was inspected directly at b6f5/data/reference/enrtl/six_species_idaes.json; no notebook result was promoted or parameter set adopted. The six species and two combined formation reactions are documented explicitly in the formulation and input table from the reference record's species order, reaction names and conserved-amount balances. The abstract and study design identify the ePC-SAFT/eNRTL arm as a nine-/six-species complete-model comparison; closure-only attribution remains restricted to common chemistry. Abstract, Introduction, formulation, comparison-design table, Methods, Results attribution and conclusion consistently distinguish a complete thermodynamic-model effect from an isolated activity/fugacity closure effect, which additionally requires common species and reaction thermodynamics. Final model-specific input tables and result conditions remain their existing insertion obligations.

---

## Current article order and cohesion — 2026-09-03

The investigator selected Results 4.1 thermodynamic model comparison, 4.2 thermodynamic parameter sensitivity, 4.3 film transport and mobility response, 4.4 numerical accuracy/cost, 4.5 LHC operating response, and 4.6 engineering interpretation. This order supersedes the section numbers in the historical preparation notes below. Thermodynamic sensitivity remains a results contribution, immediately following the model comparison.

Methods 3.3 contains thermodynamic/LHC design; 3.4 contains the relocated film-group/thickness perturbations, input table and sensitivity measure. Numerical formulations and settings are 3.5 and 3.6; performance definitions and refinement/timing are 3.7 and 3.8. The accuracy/runtime result table is in Results 4.4.1. Stable paragraph IDs and figure/table/checklist labels survive relocation. The introduction, Results transitions, synthesis and conclusion follow this same argument; the named literature review and property appendix are retained.

The generated `builds/manuscript-story-map.md` indexes paragraph IDs and sentence source lines against each section's scientific purpose. It is a derived review view; source paragraphs remain authoritative. The grouped conclusion checklist now includes the local operating/engineering finding. The checklist remains 33 rows: no empirical obligation was closed by rearranging prose. Reviewer scores and original quotations are unchanged; changed source evidence was reviewed for preservation of the previously addressed scope.

---

## Sensitivity design and Case 3C manuscript preparation — 2026-09-03

Methods now contains the agreed nine-calculation thermodynamic design, two five-reaction enthalpy directions, the pivot-preserving ln K perturbation, and the 48-point Latin hypercube design (15 factors, seed 1803). The two new checklist rows distinguish completed method/range definitions from unevaluated result figures. Results 4.4 separately reserves thermodynamic sensitivity and operating-response figures and numerical interpretations; integrated interpretation moves to 4.5. No new numerical result is asserted.

The design authority is the user-selected study in `/home/tnnrpolley21/.codex/worktrees/1b26/MEA-Absorption-Column/analyses/nccc_validation/r18_sensitivity.md` and its `inputs/r18_sensitivity/{factors.csv,thermodynamic_runs.csv,sources_and_design.json}`. Printed reaction directions retain approximately 12 significant digits; source JSON preserves full precision. Exploratory ranges are not covariance, measurement error, or probability distributions. The independent species-group/thickness design remains separate and still needs its own selected ranges.

Case 3C Methods uses the source audit in that design record: Morgan2020 Table A1 pp.18–19, Table6 p.15, and TableC2 p.27. Dry CO2/O2 are .093/.090; 318.15 K lean inlet is assumed because the measurement is NA. Gas mass flow is treated as total wet mass by explicit model convention. Source temperature coordinate ζ is transformed to the manuscript gas-inlet-origin coordinate as z/H=1−ζ, keeping the temperature pairs intact. The source record identifies Zotero parent 5D3TJVWU / PDF child HX2358GV and its PDF hash. These definitions supersede the unresolved Case3C coordinate/input note below, not other campaign cases. Final run exports must match these inputs.

Reviewer R1.8 and R2.5 now have the design and analysis prose written; their internal scores rise to 5/10 while both remain In progress. Completion still requires their evaluated responses. Current eNRTL input-table and final implementation/data identities remain separate outstanding obligations.

The supervising task subsequently reported independent eNRTL re-review passed. The retained b6f5 handoff confirms the existing imposed-313.15 K, conventional-film Henry/eNRTL comparison and its unchanged column results. Its inputs are a constructed legacy-C3 case, not the corrected published Case3C used by the new sensitivity design. This supports a bounded supporting comparison only; it does not fill the current three-arm/nonisothermal plots, R1.8 sensitivity, or R2.4 measured-case validation. The supervising task subsequently confirmed the missing primary ePC-SAFT/eNRTL comparison and resumed the eNRTL owner to add the current nine-species ePC-SAFT arm under the same imposed-temperature and conventional-film conditions. The main thermodynamic comparison therefore remains open. No numerical result from that notebook was inserted in this prose pass. Exact notebook promotion and the final selected eNRTL distribution/species mapping remain separate from its result review.

# Manuscript sources and remaining insertions

Updated 2026-09-03 for the full three-study manuscript. This author working document is not included in the paper. `main.tex` is the sole manuscript entry point; `builds/main.pdf` is its output. There is no Quarto manuscript or Quarto helper in this transfer.

## Current scientific intake — 2026-09-03

This snapshot includes the orchestrator handoff, the active absorber successor, and the eNRTL notebook. The original ac57 input snapshots below retain their historical identities. It supersedes older runtime descriptions below. Manuscript writing remains in the local `codex/reactive-film-overhaul` checkout; no solver work or result promotion was performed.

| Owner / current location | Evidence available | Still expected for this article |
|---|---|---|
| Coupled absorber, **Takeover: coupled absorber and A2 integration**, task `01a069ef-d021-7050-abc7-d38ddb17425a`; `/home/tnnrpolley21/.codex/worktrees/6c99/MEA-Absorption-Column` | Twelve-state native value assembly and signed film quadrature; orchestrator reports focused checks and independent re-review. Successor reports installation of the immutable A2 wheel and a passing final integration check; handoff: `docs/coordination/casadi_implementation_handoff.md` | Complete assembled outer derivatives and coherent column outputs; paired thermodynamic/film, refinement, sensitivity, and cost exports |
| A2 derivative actions, task `01a0695f-67e5-7212-9012-87dd6651f3e9`; `/home/tnnrpolley21/.codex/worktrees/36be/ePC-SAFT-project` | Orchestrator reports reviewed delivery, 104 tests and the 178-action study passed: Engine `22b210bb96b0bf7f125fc4245db0ad6e9bceabed`, wheel SHA-256 `c71c2bd701904bc58390f36fc5a18d9e133ec4a2e72c9055ea78482fc06164f4`; draft PR 210 stacked on 209, no merge reported | Absorber consumption and final run identity; capability checks are not column accuracy/cost results |
| Engine calorics/orchestrator, task `01a06974-7345-75a2-95b3-8e3ca066d7c7`; `/home/tnnrpolley21/Workspaces/Engineering/ePC-SAFT-project` | Total reference-plus-residual enthalpy and fixed-composition Cp in `engine/src/epcsaft/eos.py`; polynomial reference functions in `thermochemistry.py`; source transfer in `reference.py` | Second total-H actions for outer derivatives of vapor Cp and vapor partial molar enthalpies, plus the immutable identity used by the completed run; no nine measured ionic Cp values or new caloric solver are required |
| Thermodynamic fit, task `01a06835-c702-7d72-8e10-792227fee3d7`; `/home/tnnrpolley21/Workspaces/Engineering/MEA-Thermodynamics` | Selected parameters and continuous neutral-anchor caloric reconstruction; retained files include work after the old task messages | Any replacement joint-fit parameters, their retained validation, and matching thermal reconstruction; no adoption inferred from a candidate file |

### Selected reaction and caloric tables — updated together

The manuscript now uses the absorber's retained `MEA_reactive_epcsaft_2026_09_03` bundle under `/home/tnnrpolley21/.codex/worktrees/ac57/MEA-Absorption-Column/src/mea_absorption_column/data/epcsaft_datasets/`. Direct inspection verifies that `Thermodynamics/thermo_models.py` selects this dataset by default and `reactive_bundle.py` substitutes typed fitted correlations as complete records with zero additional offset. This is parameter reporting, not a completed column result.

- `parameters.json` SHA-256: `a9186c93759f2e2c02a6c913350ad06a244fff3f82503820c9962b3df8dd40d9`.
- `reaction-system.json` SHA-256: `810dfec15760cf74451df91743d6e63684cee93ddaf3e1ff4e42bf4a686afe29`. R1/R3 retain their source coefficients and offsets. Typed parameter records replace R2/R4/R5; R2 a already includes the molality conversion, so its separate offset is zero.
- `anchored-reference-thermochemistry.json` SHA-256: `a24a6b3c8b506fc659fc1bbd8a470b55919ba93da23eea27ffdf882645706185`; scientific fingerprint: `sha256:6919acbc3f1125b89363dd6997fcfd936036854768cd4c47d845d0133c8b0648`.
- Reference-generation Engine commit: `8438ce5f94a547189c91c4ec180a7782d60879d6`; wheel SHA-256: `40fba7cfb9c8414152f3e49636c49ae2e3f7099e30040d54d464ccb38355f805`. This identifies reference construction, not necessarily the later column execution wheel.
- `adoption-receipt.json` SHA-256: `bf178ed7b043e90dcca297ba9b80f1b262ef41bcdfe5e53af9211a1fe8b237e6`; decision `adopted_as_exploratory_incumbent`. Its `adopted_parameter_sha256` names the new document; incumbent fields name the previous one.

All nine reference enthalpies and 72 Cp coefficients were replaced together with the selected reaction coefficients. Printed coefficients use theta = (T − 353.15 K)/(100 K), so coefficient k is the retained coefficient multiplied by 100^k. Cp is integrated analytically for h. The reference interval is 293.15–393.15 K, anchor pressure 101325 Pa, construction grid 2.5 K, and representation degree-8 enthalpy/degree-7 Cp. EOS pure/pair parameters are unchanged from the preceding snapshot.

The upstream producer is `/home/tnnrpolley21/Workspaces/Engineering/Amine-Thermodynamics/analyses/mea_parameter_bundle/results`. Its selected parameter and caloric files match the retained copies above. Matching `calorimetry/thermal-reference-validation.json` SHA-256 is `a8089c3acbce93ca63d0f12d5e2f4f660615ea12b8ee4a19067401485dcfbca8`. Construction is owned by `analyses/mea_parameter_bundle/scripts/evaluate_direct_absorption_heat.py`; transformed reaction enthalpy includes source-reference and activity-basis transfer derivatives, not just the raw source-correlation derivative. Source-domain review remains for Hilliard anchors and primary NIST formation records.

### Prior table and result identities

The superseded printed table used parameter `00049473d53c7e8088ef3e2dbbc6a1bab058f6dc4de963ee98936b4cd9bda25e` and caloric fingerprint `sha256:a0440b08f0c3fad43f753f973568923e88a6ee6f94f523f6c3838c86b7be3b29`. That parameter remains in this checkout's older `MEA_reactive_epcsaft_bundle`; no local solver dataset was changed during this manuscript-only update. Existing figures and analysis records retain their original run identities. They are not relabeled as new-bundle results. New result deliveries must identify their actual parameter, reaction, reference, and execution Engine identities together.

### Specific input questions, not missing prose

- **Temperature taps:** `src/mea_absorption_column/data/C_cases_campaign_inputs.csv` stores legacy kelvin profiles at labels 0, 0.2, …, 0.8 treated as normalized coordinates. `NCCC_2017_absorber_temperature_profiles.csv` stores six Celsius profiles at labels 0.20, …, 1.00 without retained measurement-height metadata. Neither label set alone establishes physical height or orientation. The result owner must identify the source coordinate convention before temperature RMSE/peak comparisons. Do not combine these two lanes. Per-tap uncertainty is not retained; do not manufacture error bars.
- **Case/feed basis:** one-bed scope is 2014 K18–K20 and 2017 1C–7C; D cases are two-bed. The historical accepted table excludes K20. Corrected 2017 inputs are `NCCC_2017_model_inputs_mass.csv`; 1C–3C use the recorded 45 °C lean-temperature imputation. Preserve `reported_total_wet` mass flow and the selected dry/saturated composition conversion. `NCCC_2017_cases.csv` gives capture standard deviations 0.7, 0.5, 1.2, 0.8, 0.6, 0.5, 2.2 percentage points for 1C–7C; no equivalent 2014 capture SD is retained.
- **eNRTL:** Task `01a06992-3aa7-70b3-8471-6126cba14ef3` supplies `docs/coordination/enrtl_comparison_handoff.md`, `data/reference/enrtl/six_species_idaes.json`, and `analyses/enrtl_comparison/notebook.qmd` with its HTML companion under `/home/tnnrpolley21/.codex/worktrees/b6f5/MEA-Absorption-Column`. The calibrated source equilibrium solver and eight six-species reference states exist. The experimental source adapter now also supplies this repository's matched C3 isothermal comparison at imposed 313.15 K on two meshes: `analyses/enrtl_comparison/inputs/comparison_inputs.json`, `results/henry/column_results.json`, `results/enrtl_baseline/column_results.json`, and `figures/column_profiles/output/column_profiles.csv` (result paths relative to that analysis). This is thermodynamic-package sensitivity with common conventional transport and the retained `legacy_ratio` feed conversion; it is not EOS-only attribution or validation against nonisothermal C3 measurements. Independent re-review supported the retained control; the investigator subsequently authorized its scoped quantitative insertion, as recorded at the top of this source map. Baseline `Parameters_fit.csv` SHA-256 is `f8ed209c4e69da4a2da124d12238700284b7fdd7a80a0ceed4c0e1de8836ffdb`; sensitivity `Parameters_fixed_bicarbonate.csv` is `218857a37c48c819d11ef4b0778ffa54500138ec54254f63d6d2235b35276933`. Portable interaction/reference records and the adopted six-/nine-species reaction mapping remain to document. Zero standard-enthalpy arrays in the older fixed-composition evaluator are not physical caloric inputs; that limitation does not imply the calibrated source equilibrium solver is absent. The b6f5 manuscript remains historical and does not replace this local three-study paper.
- **Enhancement:** `Transport/Enhancement_Factor.py` actively uses the Luo-labeled 2.003e4 exp(−4742/T), 4.147 exp(−3110/T) pair after overwriting Putta coefficients. E alone is limited to [1, 10000]. The unsourced divisor 1.04542981654115 was removed (#94): Ê uses the bulk free CO2 concentration, as in the equilibrium limit of the Gaspar–Fosbøl model (Allan et al. 2025, Eq. 57) and its IDAES implementation.
- **Mobility:** `analyses/reactive_film_evidence/inputs/diffusion_anchor_assumptions.csv` retains source anchors and estimates. Polat covers 293–353 K, 10–50 wt% MEA; Melnikov's loading correction is anchored near 313 K/30 wt%; Jerng values concern dilute MEA/D2O. These do not constitute a measured nine-species Onsager matrix. Range choices in the sensitivity table must be tied to the executed variations.
- **Pressure/gas:** the article's constant-pressure, four-component ideal-gas/common-gas description agrees with the corrected absorber direction. Keep it for controlled liquid-model comparisons. Any full gas-EOS extension requires explicit gas parameters and phase reference consistency; no complete O2/N2/CO2/H2O EOS/caloric delivery was identified.

### Incremental result intake

The first completed representative coupled case can fill the relevant profile panel and its scoped finding immediately. Restrict its caption to the delivered case/arm. Add paired arms and the case sweep as they arrive. Each delivery needs case inputs and basis, calculated profiles/capture from the **same run**, parameter/reaction/Engine identities, numerical residuals/refinement, figure-ready values, and a concise supported finding. A branch merge is not required to read these files. Copy final figure assets into `docs/scientific/latex/figures/`.

Every figure/table row now carries its question, quantities/units, cases/arms, observation/calculation distinction, numerical evidence, owner, input location, and interpretation in the existing checklist Details. No new tracking service exists. Exact filenames of the new coupled exports have not yet been delivered; replace the explicitly requested input descriptions with their real paths when received.

Existing filenames are useful retrieval anchors, **not evidence that their values are corrected**: `analyses/nccc_validation/results/final/tables/nccc_one_bed_accepted_results.csv`, `method_case_contrast.csv`, and `analyses/reactive_film_evidence/results/final/tables/column_film_{capture_comparison,axial_profiles,temperature_metrics,run_provenance}.*`. The local and ac57 film capture files differ (SHA prefixes `4131aac3` and `33c1e7df`), and their provenance/status differs. Do not mix them, or promote either set as the completed coupled study. Historical energy-sign-affected outputs remain excluded.

## Reviewer restoration and input documentation — 2026-09-03

The investigator authorized restoration from the superseded revised manuscript and completion of supported input documentation. The historical baseline order is the March submission (investigator-identified), the superseded revised manuscript preserved in `legacy/manuscript-pre-reactive-film-2026-09-03/latex-source-and-build.tar.gz`, and the current article. The August submission-package filename is not evidence that it was the March submission. The existing Before scores retain their original assessment source; no fresh March PDF score is inferred.

Carried forward and adapted: the named Literature review, rate-based/model-selection synthesis, practical model strengths and limitations, definition of the ePC-SAFT driving-force comparison, qualitative transport uncertainty, and solvent-extension/applicability discussion. Archive source locations are `latex/sections/introduction.tex`, the Transport subsection of `latex/sections/model_framework.tex`, and `latex/sections/conclusion.tex`. Current text retains nine species, five reactions, the equilibrium-manifold film, and the three controlled studies. No old capture, timing, or validation values were copied.

Input additions use the selected `a9186c93` parameter document named above. Its `pairs[].coefficients[].provenance` distinguishes the MEA/water neutral-VLE fit, the fixed CO2/water and ion/water assignments, and the historically retained MEAH+/MEACOO− value. Source IDs `cai-1996-neutral-refit`, `mea-best-in-slot-campaign-2026-09-02`, and `mea-reaction-temperature-fit-2026-09-03` identify the neutral-mixture fit, CO2 dispersion selection, and R2/R4/R5 temperature adjustment. The reaction-temperature objective uses five pressure targets (including Jou 1995 at 120 °C), 22 speciation targets, and six Kim–Svendsen 2007 calorimetric intervals. Xu 2011 pressure and 120 °C calorimetry are excluded from that objective; Kim 2014 is a model-selection comparison. Full-replay evaluation cohorts are not the fitting objective. These are fitting roles, not asserted validation outcomes.

The explicit solvent dielectric equation follows `engine/src/epcsaft/_native/electrolyte.hpp`, `dielectric_solvent_component` and `mixture_relative_permittivity`: neutral components with supplied permittivity contribute `x_i M_i`; the solvent-only branch returns dielectric mass divided by solvent mass. The selected document supplies permittivity for neutral MEA and water, giving their normalized free-species mass fractions. CO2 and ions are excluded. This input description does not change an installed Engine or select a different parameter set.

The remaining reproduction inputs are the selected portable eNRTL interaction/reference records and species/reaction mapping, final numerical settings, complete primary source locators, and final software/data identities. Those obligations remain in the existing input/checklist rows. Source dates and file identities remain author notes; software-build chronology does not enter the paper.

Reviewer closure follows each original request: qualitative transport discussion closes R1.9 without requiring the optional sensitivity figure; a described solvent-fitting/evaluation procedure closes R1.12/R2.6 without requiring another-solvent results. Numerical and operating studies remain open. Reporting methods now explicitly request CPU time, peak process memory, iterations/evaluations, residual/refinement histories, mesh size, and hardware alongside wall time.

Bibliography rendering suppresses exported research-note fields through `main.tex`; the Zotero-owned bibliography remains unchanged. This prevents the private Bülow reference note from appearing in the article.

## Live checklist for authors and agents

Run `python3 docs/scientific/latex/scripts/manuscript_checklist.py --serve` from the repository root and open the printed local address. The page rescans every three seconds. An offline snapshot is generated by the same command with `--html`; `--json` returns the live item states for any agent without a browser.

The 29 content rows are in `scripts/manuscript_checklist.json`. They group the original eight figure/result-paragraph pairs and the three conclusion findings, and include the already-written Introduction. All original result obligations are retained in the grouped rows. This is a missing-content checklist, not a submission audit: a complete abstract or methods passage does not wait for final result numbers or source reconciliation.

Stable `% CHECKLIST-BEGIN: id` / `% CHECKLIST-END: id` comments identify editable passages and table locations. Preserve those markers and figure labels. Replace framed figure panels and bracketed table cells with retained values. A figure's box checks only after its linked result paragraph is also filled; the conclusion box covers all three findings. A table must be present with its assigned label and contain no bracketed value placeholders. Final source/parameter checks are stored in each row's `review` field and in nonprinting `CHECKLIST-REVIEW` comments; they remain visible in Details without holding completed writing open. `CHECKLIST-REMAINING` is reserved for genuinely absent content.

The page can filter to **Figures & tables**. Checked means the scoped content is written or inserted; it does not certify scientific validity. No unknown outcome, parameter, or solver setting should be invented to close a row.

## Figures: what will replace the eight panels

All eight result figures and their captions are owned by `sections/results.tex`. Replace each framed panel with its final figure under `figures/`, retaining the label. The exact final plotted-value file, renderer command, and input identity must be recorded here when supplied; no older result file has been designated as the source of these new comparisons.

| Current figure / label | Final display to add | Associated finding to insert |
|---|---|---|
| 2 / `fig:thermo-capture` | Henry, eNRTL, and ePC-SAFT predicted versus measured capture; signed error by case, on the same case set with common properties | Capture MAE and signed bias for each model, largest/smallest case differences, and supported ordering |
| 3 / `fig:thermo-profiles` | Axial apparent loading, molecular CO2, carbamate/bicarbonate distribution, and gas/liquid CO2 fugacities | Species and axial regions explaining the thermodynamic difference, with fugacity/loading changes |
| 4 / `fig:full-property` | Paired common-property/full-property capture changes; liquid temperature and volumetric flow; enthalpy and absorption distribution | Additional capture change, temperature-maximum change and position, and temperature-tap RMSE |
| 5 / `fig:film-capture` | Enhancement-factor/reactive-film capture, casewise capture change, and gas/liquid resistance | Capture-change range, aggregate errors, and conditions giving the largest transfer-model effect |
| 6 / `fig:film-profiles` | Axial CO2 flux, interfacial fugacity, cumulative uptake, and gas/liquid temperatures | Dominant resistance, location of the largest flux change, and redistribution of absorption |
| 7 / `fig:film-sensitivity` | Capture response to diffusivity groups; capture/temperature response to film thickness | Perturbation ranges, influential inputs, effect sizes, and persistence of the transfer-model comparison |
| 8 / `fig:solver-accuracy` | Conservative simultaneous/shooting/finite-difference/collocation profiles, mesh and film-quadrature refinement, integral material/energy balance | Agreement in capture and temperature, refinement changes, and material/energy/charge conservation at the reported settings |
| 9 / `fig:solver-cost` | Runtime versus achieved accuracy and measured equilibrium/film/column-solve cost contributions | Median runtime and spread, evaluation counts, final mesh sizes, and operating-point dependence |

Figure 1 is already a native TikZ diagram: `figures/tikz/model-framework-flowchart.tex`, styled by `figures/tikz/styles.tex` and included by `sections/model_framework.tex`. It describes the revised scientific formulation; the pilot's older chemistry and iteration sequence were not copied back.

Final result figures require quantities and units, explicit case/series identities, observation markers distinguished from calculated curves, readable legends, and differences distinguishable in grayscale. Captions will identify the exact comparison conditions and case subset. The current numbered panels are author placeholders, not calculated plots.

Result selection note for the author: the absorber-repair task reported an inherited countercurrent energy-sign error on 2026-09-03 and is correcting the runtime. Use rerun and reviewed column/temperature results from the corrected energy equations for these panels. Historical affected calculations remain preserved and must not be relabeled as refreshed results. This note is outside the manuscript.

## Remaining prose

The eight findings above correspond to eight bracketed passages. One additional bracketed passage in `sections/results.tex` needs the cross-study synthesis: relative thermodynamic, transfer, and numerical effects; the supported model/method choice; and the capture/temperature evidence for that choice.

Three bracketed conclusion passages in `sections/conclusion.tex` share one checklist row and need the principal thermodynamic, transfer/sensitivity, and method/runtime/accuracy findings. The abstract is complete as a description of the problem, formulation, study design, and methodological contribution; its final editorial pass can incorporate the principal numerical findings. That enrichment is recorded as a review note, not missing abstract content. These statements reuse the final results, not additional studies.

## Exact method, parameter, and reproducibility additions

The table below retains the original detailed obligations as a reference for final reconciliation. The live JSON distinguishes completed writing from the four tables still requiring values and from source-review notes. This historical inventory is not a list of wholly unwritten sections.

| Item | What will be added or completed | Manuscript source |
|---|---|---|
| Conserved basis | Written: two material rows B, the Engine-enforced molar-mass row, fixed-zero charge, and normalized feed mapping; reconcile final species/mass identity | `sections/model_framework.tex`, equilibrium subsection |
| eNRTL comparison | Selected activity equations, solute/solvent reference transformation, parameters and parameter identity; explicit common gas fugacity convention | `sections/model_framework.tex`, thermodynamics; `appendices/appendix_properties.tex` |
| Interfacial energy | Selected phase and temperature for transferred-material partial molar enthalpy, its exact definition, and the matching sensible-transfer closure | `sections/model_framework.tex`, heat transfer |
| Enhancement reference | Exact enhancement function, reaction-rate coefficients, concentration units, source and temperature/composition domain | `sections/model_framework.tex`, enhancement subsection |
| Case and observation definition | Final case set for each study, wet/dry gas composition and four-component conversion, observed-temperature tap positions and available measurement uncertainties | `sections/methods.tex`, operating cases; result captions |
| Common model inputs | Packing height/area/voidage/hydraulic diameter, packing and transfer coefficients, fixed operating/model parameters, and the parameters changed in each study | `sections/methods.tex`, common model-parameter table |
| Numerical formulations | Exact finite-difference endpoint stencil, selected shooting integration/root and nonlinear algorithms, collocation implementation, initial meshes and physical scaling values | `sections/methods.tex`, BVP formulations and scaling |
| Solver settings | Equilibrium, interface-root, quadrature, integration, boundary and column tolerances; mesh/node limits; repeat count; timing scope, hardware and thread configuration | `sections/methods.tex`, settings/refinement/timing table |
| Numerical comparison table | Final settings alongside refinement changes, conservation/accuracy measures and timings, all on identical equations | `sections/methods.tex` and the solver results |
| Thermodynamic parameter record | Complete selected ePC-SAFT and eNRTL pure/pair parameters, association topology/interactions, options, sources and applicable ranges; verify the existing nine-species table against final inputs | `appendices/appendix_properties.tex` |
| Reaction constants | Verify the existing five-reaction coefficient table against the final reaction system; complete standard-state offsets/conversions, sources and each source temperature domain | Same appendix and parameter table |
| Nine-species calorics | Inserted: three neutral anchors, five transformed reaction constraints, ionic reference convention, nine reference enthalpies and Cp polynomials; reconcile the final runtime identity and source ranges | `appendices/appendix_properties.tex`, caloric subsection |
| Physical-property coefficients | Complete the surface-tension, viscosity, diffusivity, sensible-heat-capacity, thermal-conductivity, holdup and gas/heat-transfer definitions and coefficient sets used in the final common-property calculation, with sources, units and domains | `appendices/appendix_properties.tex`; transport subsection in `sections/model_framework.tex` |
| Mobility inputs | Verify each existing species diffusivity against final inputs; add its measurement/estimation source and range, and the distinct physical diffusivity defining film thickness | appendix |
| Sensitivity specification | Exact perturbed input groups, multipliers/ranges and rationale, fixed conditions, and whether the variation affects mobility or the thickness-defining transfer coefficient | Film sensitivity subsection and its figure caption |
| Code identity | Archived absorber revision, immutable Engine commit and wheel SHA-256, and exact parameter identities used for the figures | `sections/code_availability.tex` |
| Data identity | Final deposit/revision containing exact plotted values, case inputs, casewise analyses and figure provenance | `sections/data_availability.tex` |

After table and figure insertion, reconcile the case captions and parameter identities, replace the linked bracketed findings, enrich the abstract/conclusions with the supported results, and preserve the CHECKLIST-BEGIN/END marker comments. Scientific validity ranges remain scientific definitions; development-state descriptions do not enter the manuscript.

The activity subsection now defines the excess-Gibbs chemical potentials and reference conversion without substituting the repository's neutral three-component NRTL routine for electrolyte NRTL. The electrolyte-specific interaction expression/records still belong to the additional thermodynamic-input table. The gas-side transferred-enthalpy convention follows `src/mea_absorption_column/Transport/Flux.py` and the gas reference integral in `Properties/Thermophysical_Properties.py`. Neither addition asserts a new computed comparison result.

## Tables and their present owners

| Tables | Editable source | Source of content |
|---|---|---|
| Thermodynamic descriptions | `sections/introduction.tex` | Cited literature comparison |
| Controlled study design and common column inputs | `sections/methods.tex` | Paired comparison definitions and current packing/geometry constants |
| NCCC operating inputs | `tables/nccc_one_bed_case_scope.tex` | `analyses/nccc_validation/results/final/tables/nccc_one_bed_case_scope.csv`; measured input/capture record |
| Species basis, reaction coefficients/ranges, pair and association parameters | `appendices/appendix_properties.tex` | Current reactive bundle; primary-source gaps remain in the checklist |
| Apparent-volume, surface-tension, viscosity, heat-capacity and conductivity coefficients | `appendices/appendix_properties.tex` | Existing manuscript equations reconciled against current property modules |
| Nine-species pure parameters and species diffusivities | `tables/epcsaft_parameter_summary.tex`; `appendices/appendix_properties.tex` | Current parameter document and explicit mobility estimates |

| Numerical settings and accuracy/runtime comparison | `sections/methods.tex` | Prepared table layouts; populate from the paired run settings and numerical results |
| Sensitivity multipliers and range rationale | `sections/results.tex` | Prepared input table; populate from the executed sensitivity design |
| Additional eNRTL/dielectric inputs | `appendices/appendix_properties.tex` | Prepared parameter table; populate from the selected electrolyte model records |
| Nine-species calorics | `appendices/appendix_properties.tex` | Inserted selected v2 neutral-anchor reconstruction; exact identity and remaining runtime/source reconciliation above |

Table numbering is generated by LaTeX and follows the current PDF.

Paths beginning `analyses/` or `src/` are relative to the repository root; other paths in this document are relative to `docs/scientific/latex`. No scientific generator is invoked by the manuscript build. Older result plots and six-species/solver-diagnostic tables remain outside the active input tree and do not supply the new figures.

## Visual-pilot carryover

Compared against the referenced task “Quarto MEA manuscript visual pilot” and the actual working tree on `codex/quarto-latex-pilot`, whose committed tip is `0d4e552` and whose later presentation work is uncommitted.

Already retained: CAS class/title/page furniture, native TikZ geometry and shared color/arrow styles, booktabs, siunitx quantities and numeric columns, threeparttable operating-input notes, portrait layout, real caption-owning floats, microtype, xurl, and bibliography wrapping. Older redesigned tables remain on disk; their obsolete scientific contents are not reintroduced.

Added in this follow-up: semantic ordinary/partial derivative commands, an upright integration differential, semantic linked references through cleveref, and this updated source-and-insertion record. Existing equation operands, fixed-variable subscripts, chemical species, units, values and labels are preserved. The standalone diagram build can use the existing embedded TikZ source without a second drawing.

Quarto sources, renderers, configuration, boundary-check scripts and a second manuscript edition are excluded by the investigator's instruction. PGFPlots and algorithmicx were not used by the pilot and are not missing ports. The pilot's old state-symbol aliases and shaded-region style are not copied where the revised equations/diagram do not use them. CSE visual QA is run on the actual CAS PDF; its result and manual disposition belong in `QA_REPORT.md`.

## Targeted methods completion — 2026-09-03

The ten-item writing pass preserved the current manuscript structure and reused applicable material from the archived `latex/sections/model_framework.tex` (lines 196–277), `latex/sections/methods.tex` (lines 17–113), and `latex/appendices/appendix_properties.tex` (lines 6–173). The archive remains unchanged. Numerical-method and property prose already transferred in the full-paper revision was retained. The older kinetic coefficient, density expression, heat-capacity typo, gas-viscosity forms, and run-specific settings were not reinstated.

The conserved matrix and common one-bed inputs are filled. Enhancement, case conversion, endpoint stencils, reaction ranges, ePC-SAFT pair/site data, property coefficients, mobility assignments, and sensitivity procedure are drafted. That earlier pass treated final selections and source checks as drafting blockers. The content-focused pass above supersedes that counting rule; it preserves those checks as review notes and places missing numerical inputs in named tables.

Evidence owners: `src/mea_absorption_column/config/Constants.py`; `misc/Convert_Data.py`; `Transport/Enhancement_Factor.py`, `Hydraulic_Variables_Correlations.py`, and `Transfer_Coefficients.py`; `BVP/Methods/Finite_Difference_Solve.py`; `Properties/Transport_Properties.py` and `Thermophysical_Properties.py`; and `data/epcsaft_datasets/MEA_reactive_epcsaft_bundle/{reaction-system,parameters,bundle}.json` under the package. The wetting-area equation now matches the implemented exponent 0.12 and the factor of void fraction in the packing-length definition. Its coefficients 1.42 and 0.12, and the packing constants C_L = 0.203 and C_V = 0.35, are the fitted values of Chinen et al. 2018, Supporting Information Table S3 (Zotero `KJ688HMG`, attachment `6WCMFD9H`; closed #84); Tsai 2010, Eq. 6.10 (Zotero PDF `6BCKIAXT`) gives 1.34 and 0.116. The liquid C_p,CO2 term of `Thermophysical_Properties.heat_capacity` gives the loaded liquid the CO2-free solvent mass heat capacity and is exported with the profiles; it does not enter the energy balance, because `misc/special_functions.py:f_dHl_dT` uses only the MEA and water terms of the constant-CO2-enthalpy correlation. The nine-species pressure-drop evaluation in `BVP/ABS_Column.py` is computed and discarded (pressure is constant), so the article no longer mentions it. The previously written viscosity expression was rechecked and retained.

Mobility source anchors remain in `analyses/reactive_film_evidence/inputs/diffusion_anchor_assumptions.csv`; complete primary citations and source domains remain open. The sensitivity group description is an author-defined procedure; final group membership and multipliers must match the executed campaign. The current ac57 callback maps normalized apparent feed through the complete Engine invariant matrix; the older trace-seeded adapter is not the intended final derivative formulation. No result numbers, final run settings, or final software/data identities were inferred from historical calculations.

## Property-source comparison (R4b, C3, A4 water offset) — 2026-11-30

`sections/results.tex` R4b, `sections/conclusion.tex` C3 and the water offset in `appendices/appendix_properties.tex` A4 (issue #95) trace to `analyses/nccc_validation/results/runs/water_vaporization_43990_20261130/`: `temperature_summary.json` (capture MAE, matched-tap RMSE, mean liquid deviation, ePC-SAFT minus correlation capture and peak liquid temperature) and `case_comparison.csv`, written by `analyses/nccc_validation/scripts/summarize_water_vaporization.py`. The correlation arm uses the 43.99 kJ/mol water offset (`WATER_VAPORIZATION_ENTHALPY` in `src/mea_absorption_column/Properties/Thermophysical_Properties.py`); the ePC-SAFT arm is `analyses/nccc_validation/results/runs/fitA_epcsaft_properties_20261128/inlet_humidity_*`. Case 3C density alone is `density_only_3C` in the 20261130 set; the enthalpies-alone bound comes from `fitA_epcsaft_properties_20261128/enthalpy_only_3C` against the corrected `correlation_3C`. Nine-species BVP model, NCCC 2017 Cases 1C–7C, fit-A ePC-SAFT; model-to-model and model-to-plant comparisons only.

## Twelve-state enhancement-film values (abstract, T1, T2, T4, C2) — 2026-11-30

The enhancement-factor film values in the abstract (`main.tex`), `sections/results.tex` T1, T2 and T4, `sections/conclusion.tex` C2, `tables/twelve_state_capture.tex` and the twelve-state figure trace to `analyses/nccc_validation/results/runs/issue94_twelve_state/`: `summary.json` (capture by case and mesh, 1C–7C mean absolute errors) and `tap_temperatures.json` (35-tap liquid and vapor root-mean-square errors and mean deviations at 129 nodes). These runs evaluate E without the removed divisor (#94).

## Twelve-state species-resolved article — 2026-11-30

This pass makes the twelve-state column the only model and the species-resolved film the lead film. It supersedes the two 2026-11-30 sections above for the current article: the R4b property-source comparison and the nine-species results, figures and tables are no longer input (their runs and files stay in the repository), and the enhancement-film values now come from the #109 trapezoidal records below. The nine-species model is cited as `polleyReactiveEPCSAFTModeling2026`.

Record abbreviations, relative to the repository root:
- **#109**: `analyses/nccc_validation/results/runs/issue109_twelve_state/` — `README.md`, `article_number_comparison.csv` (trapezoidal column), `capture_comparison.csv`, `tap_temperatures.csv`, `operating_responses.csv`, `thermodynamics_responses.csv`, `responses.json`, `gas_basis_responses.csv`, `humidity_responses.csv`, `case_3c_profiles.csv`, `summary.json`.
- **SF**: `analyses/species_film/README.md` (Dugas fit, group multipliers, holdout, standalone checks, mobility sensitivity, Case 3C film-cell refinement).
- **SF7**: `analyses/species_film/results/runs/seven_case/` — `README.md`, `summary.json` (`mesh`, `axial_refinement_diagnosis`), `capture.csv`, `cost.csv` (`end_to_end_ratio`), `axial_profiles.csv`, `temperature_taps.csv`.
- **DW**: `analyses/species_film/results/runs/transport_basis/dugas_slope/comparison.json` (fit-A against measured equilibrium pressures and frozen holdout slopes).
- **RFI**: `analyses/rigorous_film_inputs/README.md`, `rate_coefficients.csv`, `transport/ionic_diffusivities.json`.
- **Inputs**: the per-case input files named in the SF7 requests (gas-inlet pressure, dry O₂ fraction); conversion rules in `analyses/nccc_validation/inputs/joint_fit_f2/case_rules.md`.

| Article location | Values | Record |
|---|---|---|
| `main.tex` abstract | 3.34 pp species film; 3.85, 4.69, 6.88 pp reduced (ePC-SAFT Henry), manifold, enhancement; complete-film comparison (rate expressions and CO₂ diffusivity also differ: species Putta/Gondal and Luo D_CO₂, reduced Luo k₂ and property-correlation D_CO₂); difference 0.07 pp without 7C (3.44 vs 3.51 pp, six cases); liquid RMSE 8.57 → 9.20 K; 6C +12.5 pp; 7C upper taps up to 26 K; κ = 0.590; 30–65 % VLE offset (sampled rich Dugas groups); mobility span 3.2 pp | SF7, #109, SF, DW |
| `sections/model_framework.tex` M6 | vapor CO₂ dispersion 173.44 K, kij 0.01326 | `src/mea_absorption_column/data/epcsaft_datasets/MEA_neutral_vapor/parameters.json` (SHA-256 `a5ff7a3a…`, the `gas_parameters` input of the #109 and SF7 runs; `pc-saft.json` in the same folder, with 169.21 K and zero kij, is the four-species vapor input for the nine-species column and is not used here). m 2.0729 and σ 2.7852 Å equal Gross and Sadowski Table 2; 173.44025 K is source `mea-best-in-slot-campaign-2026-09-02` (pressure/speciation calibration, 1.025 × 169.21 K); kij 0.013262879 is source `mea-retained-phase-two-artifact`, whose fit data are not recorded — open |
| `sections/model_framework.tex` M19–M22 | film equations, 96 cells, Ha ≤ 6 grading, 1075 unknowns per node, D laws and exponents 0.8/0.6, T/μ ion scaling | SF, RFI, `src/mea_absorption_column/Transport/Species_Film.py` |
| `sections/methods.tex` E1, `tables/nccc_one_bed_case_scope.tex` | gas-inlet pressures 110.7, 112.5, 110.9, 110.4, 108.7, 112.4, 107.7 kPa; dry y_O2 0.108, 0.109, 0.090, 0.075, 0.110, 0.109, 0.091 | Inputs |
| `sections/methods.tex` E11–E13 | 48 settings, 0.091 m, 0.003852 m², loadings 0.252–0.496 | SF; RFI source inventory (Dugas Tables C.1–C.2) |
| `sections/methods.tex` E3b | tolerance 1e-7, 60 iterations, meshes 33/65/129, 96/192 cells, film defects below 1e-6 | #109 `README.md`, SF7 `README.md` |
| `sections/methods.tex` E9 | mobility factors 2, 2, 3, 3, 3, 2 | RFI ion table |
| `sections/results.tex` D1, `tables/dugas_group_multipliers.tex` | κ = 0.590; LOGO 0.514–0.696; group multipliers 1.849/0.791, 0.550/0.522, 0.357/0.605; holdout 0.347, 30, highest sampled; 35.4 % | SF |
| `sections/results.tex` D2 | holdout +12.9 % / −45.0 %; 30 (highest sampled) still −35.4 %; 30× value from DW `profile.json` (−0.354); film solution verified at this condition by the D4 fast-rate check; carbamate saturation/F3 stated as an untested hypothesis and gas-side limitation as not excluded (the #111 closing comment asserts both without a retained test) | SF; DW; `fast_comparison.json` |
| `sections/results.tex` D3 | 30–65 %; 1473 vs 4216 Pa (313.15 K), 7289 vs 16157 Pa (333.15 K) at loading 0.496 | DW |
| `sections/results.tex` D4 | 1.5e-8; 7.7e-5 vs 2.0e-4 mol m⁻² s⁻¹ (six settings, 333.15 K, loading 0.496) | SF (standalone verification); `analyses/species_film/results/runs/transport_basis/fast_comparison.json` (group 7) |
| `sections/results.tex` T1, `tables/twelve_state_capture.tex` | species 3.34/+2.27 pp and per-case capture; reduced 3.85 (+0.99), 3.92, 4.69, 6.88 pp at 129 nodes; at 65 nodes 3.85, 3.92, 4.70, 6.89 pp; RMSE table | SF7 `capture.csv`, `summary.json`; #109 `capture_comparison.csv`, `article_number_comparison.csv` |
| `sections/results.tex` T2 | 3C 88.49/89.5/86.83 %; 1C–4C −1.01 to +1.54; 6C +8.88 → +12.47; reference films +3.54 to +21.51; uptake 1.278→1.344 and 0.620→0.648 mol s⁻¹; 7C −5.92 → −2.74 | SF7 `README.md`, `capture.csv`; #109 `capture_comparison.csv` |
| `sections/results.tex` T3 | RMSE 9.20/10.40 vs 8.57/9.82 K; mean +4.52/+2.85 K; 0.23 K; 1.2 K; 17.75 vs 5.76 K; 342.6–349.5 K vs 324.35–331.35 K; 16.83–25.12 K; species 17.78–25.79 K; CO₂ gas-side resistance median 2.4 % (6C) and 3.0 % (7C) of gas + kinetic + manifold resistance, reduced finite-rate film, 129 nodes; 7C peak vapor water 34.8 % (reduced, 129 nodes) and 35.7 % (species, 65 nodes) by mole from F_V_H2O over total vapor flow with constant N₂ + O₂; coupled water/heat transfer untested; all films overpredict the four upper taps, cause unresolved | #109 `article_number_comparison.csv`, `tap_temperatures.csv`; SF7 `temperature_taps.csv`; `analyses/nccc_validation/results/runs/issue103_mesh/finite_rate_{6c,7c}_trapezoidal_129/attempt.json` (`diagnostics.finite_rate_film`, `result.profile`); SF7 `7C/species_n65_m96/attempt.json.gz` |
| `sections/results.tex` T4 | 0.022 pp, 0.04 K (33→65); 0.006 pp, 0.004 K (65→129); 0.003 pp (96→192 cells, Case 3C only); reduced films 0.014 pp at most (manifold, 5C; 0.004 pp for the ePC-SAFT-Henry reduced film); species solve 117–280 s median wall from the reduced profile, reduced profile 37–179 s, about 85 % Engine time, <1 % MUMPS (3C/7C, 33/65 nodes, 5 repeats, Ryzen 9 5900XT) | SF7 `summary.json` (`mesh`, `axial_refinement_diagnosis`); SF; #109 `README.md`; `analyses/solver_cost/results/runs/ryzen_5900xt/summary.json`, `measurements.csv` (#21) |
| `sections/results.tex` T5 | N₂O analogy lower by 1.10–5.33 pp; 6C +3.54; 3C/4C −7.30/−5.01; MAE difference 0.07 | #109 `capture_comparison.csv` |
| `sections/methods.tex` E3b linear solvers | outer CasADi IPOPT: MUMPS 5.4.1 (CasADi 3.7.2 default, no linear solver set in `src/mea_absorption_column/BVP/Methods/Casadi_Collocation.py`); Engine phase solves: MA57 | `uv.lock` (casadi 3.7.2); IPOPT banner "running with linear solver MUMPS 5.4.1"; result `linear_solver` fields |
| `sections/methods.tex` E3b continuation | comparison films at 65 and 129 nodes; retained-profile continuation where recorded (enhancement pairs start from the case inputs) | #109 `baseline/*/*/n*/attempt.json` (`initialization`) |
| `sections/results.tex` T6 | 3C 86.05–89.23 % (3.18 pp); 7C 71.62–74.39 % (2.77 pp); species minus reduced 1.67 (3C), 3.18 (7C) | SF; SF7 `summary.json` |
| `sections/results.tex` S1–S3, `tables/case3c_sensitivity.tex` | baseline 86.83 %; loading +4.81/−6.20; flow −1.43/+0.93; T +0.13/−0.07; kij −1.06/+1.00, −0.54/+0.53; R4 +0.44/−0.43; R5 +0.65/−0.63; viscosity +0.67/−0.65; D_CO2 +0.58/−0.59; k_L −1.87/+1.44; peak shifts −0.25/+0.24 K, ≤ 0.20 K; resistances +7.9 %/−2.9 %; mesh change ≤ 0.0011 pp | #109 `operating_responses.csv`, `thermodynamics_responses.csv`, `responses.json` (transport), `README.md`, `article_number_comparison.csv` |
| `sections/results.tex` S4 | density +0.004 to +0.101; humidity −0.0046 to +0.0016; dry mass −0.048 to −1.831, about 5 % flow; 3C −1.28 to 85.54 % | #109 `humidity_responses.csv`, `gas_basis_responses.csv`, `README.md` |
| `sections/results.tex` R15 | 2.123 vs 2.088 kg s⁻¹, 101.68 %; 65 nodes 2.121; 0.11 %; manifold 89.80 % | #109 `README.md` |
| `tables/transport_applicability.tex` | Case 3C reduced finite-rate peak 349.9 K; Hatta 120–570 | #109 `article_number_comparison.csv` (`case_3c_peak_liquid_temperature`, `case_3c_hatta_range_finite_rate`) |
| `appendices/appendix_reactive_inputs.tex` C | F1 3.1732e9 / 4936.6 K, F2 1.0882e8 / 3900 K (Putta correlation I, 293–343 K, loading 0–0.4); F3 2.327e11 / 5090.9 K (Gondal Eqs. 25a–25b, 298.15–333.15 K); ion table and factors; Weiland viscosity 2.14 and 1.38 mPa s | RFI `rate_coefficients.csv`, `transport/ionic_diffusivities.json`, README ion table |
| `appendices/appendix_properties.tex` A3 | Amundsen 2009 densities outside the fit objective: loaded 53 rows, ePC-SAFT 0.51 % vs correlation 3.49 %; unloaded 30 rows, 0.20 % vs 0.46 % | `analyses/liquid_density/results/runs/fit_a/density_fit_split.json` (`summary`, `held_out` rows) |
| `appendices/appendix_properties.tex` A4 | Kim and Svendsen 2007: 37 points at 313.15 K, mean signed −2.43 kJ mol⁻¹, 13 within 2.2 %; 29 points at 353.15 K, −9.30 kJ mol⁻¹, 2 within; 20 points at 393.15 K not compared | `analyses/nccc_validation/results/runs/fitA_epcsaft_properties_20261128/C5_absorption_enthalpy.csv` (rows with `source` = Kim and Svendsen 2007), `C5.json` |
| `sections/results.tex` R14 | 3.85 → 3.34 pp; +0.99 → +2.27 pp; 0.07 pp without 7C; closures differ in rate expressions and CO₂ diffusivity | SF7 `capture.csv`; SF (Dugas comparison: reduced film uses correlation D_CO₂ and Luo kinetics); `sections/model_framework.tex` M17b, M21b |
| `sections/conclusion.tex` C1–C5 | restates the values above, including the C1 complete-film comparison and 0.07 pp without 7C | as above |

Generated displays: `tables/twelve_state_capture.tex` and `figures/twelve-state-capture-temperatures.pdf` come from `analyses/nccc_validation/figures/twelve_state/scripts/render.py` (species column added from SF7); `figures/species-film-capture-temperature.pdf` comes from `analyses/species_film/scripts/plot_nccc.py`. `tables/dugas_group_multipliers.tex`, `tables/case3c_sensitivity.tex` and the two appendix C tables are hand-set from the records listed.

Left out as untraced: a carbamate-route rate ratio "near 10⁴" from discussion notes. Open: the data behind the vapor CO₂–water kij are not recorded; the article gives it as an input kept from the earlier parameter set. Linear solvers are traced in the E3b row.

## Integrated comparison studies — 2026-12-02

This pass adds the completed comparison studies on `main` (`35db78dc`) to the twelve-state article. Fit A, κ = 0.590 and the 3.34 pp baseline are unchanged. It supersedes these statements of the 2026-11-30 section: T3/C2 (Case 7C water and heat transfer "not tested"; the T3 gas-side resistance of Case 6C is no longer printed), R16/C5 (eNRTL comparison as future work) and the T4 cost total, which is now given beside the retained 117–280 s medians. Article names differ from record names: "earlier enhancement-factor column" is the nine-species (seven-state) column, "six-parameter eNRTL" is `local_6param_packet_v1`, "exploratory set" is PAS, and the three enthalpy treatments of `tables/enrtl_comparison.tex` are arms A0, A1 and A2.

Record abbreviations, relative to the repository root:
- **#107**: `analyses/nccc_validation/results/runs/issue107_common_basis/` — `README.md`, `parity.csv`, `captures.csv`, `metrics.csv`, `delta_metrics.csv`.
- **#92**: `analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010/` — `README.md`, `attribution.csv`, `fixed_state.csv.gz`.
- **#115C**: `analyses/enrtl_comparison/results/runs/issue115_calorics/` — `README.md`, `summary.csv`, `cases.csv`, `attribution.csv`, `differential_heats.csv`.
- **#115F**: `analyses/enrtl_comparison/results/runs/issue115_species_film/` — `README.md`, `summary.csv`, `cases.csv`, `sensitivities.csv`.
- **#105**: `analyses/nccc_validation/results/runs/issue105_htc_7case/` — `README.md`, `summary.csv`, `summary.json`, `tap_errors.csv`.
- **#114D / #114N / #114X / #114P**: `analyses/species_film/results/runs/` `issue114_pas_dugas/`, `issue114_pas_nccc_7case/`, `issue114_independent_crosschecks/`, `issue114_puxty2010/` — each `README.md` and its CSV files.
- **#21**: `analyses/solver_cost/results/runs/issue21_38fba6d4_7case/` — `README.md`, `measurements.csv`, `parity.csv`.
- **#102**: `analyses/mdea_shahid_r2/results/runs/issue102_part_b_species_film/` — `README.md`, `summary.csv`.

| Article location | Values | Record |
|---|---|---|
| `main.tex` abstract | 6.26 pp earlier column on the wet basis; fit A 5.66 pp and eNRTL about 4 pp (3.98, 4.05) in the earlier column, dry basis; 12 and 14 pp (11.92, 13.97) in the species-resolved column, κ not refitted | #107 `metrics.csv`; #92; #115F `summary.csv` |
| `sections/methods.tex` E3b, `sections/results.tex` T4 (batched derivatives) | summed CPU 1082.0 → 821.0 s, wall 1167.7 → 823.5 s; one run per case and setting on a shared host; reduced seeds excluded; capture and taps unchanged at printed precision | #21 `measurements.csv`, `parity.csv` |
| `sections/methods.tex` E14 | ten shared feed quantities, 7 wet and 7 dry pairs; remaining formulation differences | #107 `parity.csv`, `README.md` |
| `sections/results.tex` T8 | earlier column 6.26 pp, 9.75/11.01 K; species 3.34 pp, 9.20/10.40 K; species lower by 3.99 pp mean, 7.64 pp in 6C; vapor parameters ≤ 0.0011 pp, inlet pressure −0.055 pp, humidity +0.014 pp (means) | #107 `metrics.csv`, `delta_metrics.csv` |
| `sections/results.tex` S4 (dry reading) | species 3.20 pp, 8.75/9.95 K, mean shift 0.789 pp; earlier column 5.70 pp, 9.36/10.62 K. Morgan et al. (2020), Table A1 gives no moisture basis for the gas mass flow, and the basis of tag FI-1001 was not found | #107 `metrics.csv`, `delta_metrics.csv`, `README.md` |
| `sections/methods.tex` E15 | six species; Gibbs–Duhem residual up to 0.10; dry-mass saturated feeds in the earlier column and wet-mass feeds in the species-resolved column; shared correlations; κ = 0.5902 inherited from the fit-A calibration | #92, #115C, #115F `README.md` |
| `tables/enrtl_comparison.tex` | MAE, bias and RMSE of the ten calculations (Zhang A0: MAE 3.98497, vapor RMSE 9.5948) | #115C `summary.csv`, `cases.csv`; #115F `summary.csv`, `cases.csv` |
| `sections/results.tex` N1 | 6C +18.74 → +5.85 pp; 7C −0.40 → −11.77 pp (fit A → Zhang, A0) | #92 `README.md` |
| `sections/results.tex` N2 | A1−A0 mean capture +0.23 (fit A), +0.35 (Zhang), +0.19 (six-parameter) pp; heats at 333.15 K and loadings 0.25/0.50: −84.45/−69.11, −91.43/−67.67, −89.36/−63.63 kJ mol⁻¹; Zhang − fit A −7.53 ≈ −2.61 − 3.94 − 0.99 pp; median ratios 0.49 (free CO₂) and 1.21 (fugacity) at 707 states | #115C `attribution.csv`, `differential_heats.csv`; #92 `attribution.csv`, `fixed_state.csv.gz` |
| `sections/results.tex` N3 | 11.92/13.97 pp, all seven cases low; F3 (Gondal channel) off below 0.0013 pp and 0.0003 K | #115F `summary.csv`, `sensitivities.csv` |
| `sections/methods.tex` E16, `eq:liquid-heat` | interface energy balance and penetration-theory coefficient; wall probe 9.39 kW; 10 kJ mol⁻¹; half area; the production column keeps T_i = T_L | #105 `README.md`; `src/mea_absorption_column/Transport/Liquid_Heat.py` |
| `sections/results.tex` T7 | liquid RMSE 9.20 → 8.12 K, vapor 10.40 → 9.55 K, MAE 3.34 → 4.46 pp; 7C at 3.6 m +17.78 → +16.47 K; reversal 4.26 m, 137 kW vs 19 kW; reduced-film probes (33 nodes) +15.60 K, others +12.69 to +16.24 K, half area −1.34 K; species half area (65 nodes) 2.25 m, 66 kW, 75.89 %, errors +0.17/−1.37 K at 3.6/4.8 m and +12.46/+9.69 K at 1.2/2.4 m | #105 `README.md`, `summary.csv`, `tap_errors.csv` |
| `sections/methods.tex` E17 | added static pressures, three bounds, open gradient and phase checks, κ = 0.6430; Amine-Thermodynamics #450 remains open and the set is not adopted | #114D, #114N `README.md`; Amine-Thermodynamics #450 |
| `sections/results.tex` R14c | capture lower by 0.41–5.10 pp; 6C +12.47 → +7.83; 7C −2.74 → −7.83; MAE 3.34 → 3.49; liquid RMSE 9.20 → 8.89 K; Wong, 17 rows at loading ≥ 0.75, 74.6/57.9 %; Hartono loaded 30 mass %, concentration basis, 70.5/69.9 %; Luo 55 loaded 5 M rows 19.9/18.2 %; Puxty ten coefficients 37.8/38.4 % (calibrated κ) and 30.7/32.4 % (κ = 1) | #114N, #114X (`solubility_comparison.csv`, `flux_comparison.csv`), #114P (`kg_comparison.csv`) |
| `sections/conclusion.tex` C2, C2b, C5 | restates T7, T8, N1–N3; MDEA run R2 of Shahid et al.: 45.33 % adiabatic, 54.39 % with an assumed 15 W m⁻² K⁻¹ wall coefficient, 55.8 % measured | as above; #102 `summary.csv`, `README.md` |

The bibliography snapshot was refreshed by the build's own sync from the Zotero export; it adds `puxtyComparisonRateCO22010`, which the export holds twice (the duplicate key ends in `a`). Left out of the article: the conductivity data behind `eq:liquid-heat` and the MDEA kinetic and transport sensitivities, which do not change a printed conclusion.

## Intercooled three-bed cases — 2026-12-03

This pass adds the intercooled NCCC cases on `main` (`eaba7d80`) to the article. Fit A, κ = 0.590 and all one-bed values are unchanged. Article names differ from record names: "exploratory rich-loading parameter set" is PAS, "K6, adjusted loading" is `K6-corrected`, "reduced film" is `finite_rate_film` with the `epcsaft_free_co2` Henry basis, and the two exploratory species-film columns are the arms `pas_fixed` (0.5902) and `pas_refit` (0.6430). K6 and `K6-corrected` share one measurement, so the article counts four modeled cases and three experimental runs and prints no mean error over them.

Record abbreviations, relative to the repository root:
- **#19B**: `analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled/` — `README.md`, `summary.json`, `attempts.csv`, `inputs/`.
- **#114I**: `analyses/species_film/results/runs/issue114_pas_intercooled/` — `README.md`, `summary.csv`, `summary.json`, `3A_taps.csv`, `driving_force.csv`.

| Article location | Values | Record |
|---|---|---|
| `main.tex` abstract | 9–19 pp (fit A, 9.27–19.31) and 7–14 pp (exploratory, 6.82–14.17 at κ = 0.5902; 6.84–14.30 at 0.6430), species-resolved film | #114I `summary.csv` |
| `sections/model_framework.tex` M24, `eq:intercooler` | temperature blend, six continuous conserved quantities, duty as the liquid-enthalpy difference, positive when heat is removed | #19B `README.md`; `src/mea_absorption_column/BVP/Methods/Casadi_Collocation.py` (`coolers`); `src/mea_absorption_column/column.py` (`Q_W`) |
| `sections/methods.tex` E1b | Akula et al. (2021) SI Tables S17 and S18, columns 5 (K6) and 7 (K9); Morgan et al. (2018, `Morgan2018a`) SI Table S3 for capture and S4 for the adjusted loading 0.365; Morgan et al. (2020) Table A1 (81.1 ± 0.6 %), Table 4 (79.7 %) and Table C1 | #19B `inputs/source_locators.csv`, `inputs/akula_S17_S18.csv` |
| `sections/methods.tex` E1c, `tables/nccc_intercooled_scope.tex` | draw fractions 7539.09/7063 and 7179.52/7063 (capped at 1), 3832.25/3337 (capped at 1) and 2335.07/3337 = 0.69975; gas mole fractions from the molar feeds; 3A saturated gas, full draws and 40.0 °C returns assumed | #19B `inputs/*.case.json`, `README.md` |
| `sections/methods.tex` E3c | 17 nodes per bed; 17→33 in K6, K9 and 3A (both returns) and 33→65 in K6: at most 0.0073 pp, 3A RMSE at most 0.041 K (0.034 K at 43.4 °C), fit A reduced film only; two-bed zero-draw 3C equals the single bed for both films | #19B `summary.json` (`mesh_refinement`, `zero_draw`), `attempts.csv` |
| `tables/intercooled_capture.tex`, `sections/results.tex` B1, B2 | capture, rich loading and 3A RMSE of the 20 calculations; fit A to exploratory −2.45 to −5.21 pp and −0.0112 to −0.0117 mol/mol at κ = 0.5902; 0.5902 → 0.6430 +0.01 to +0.13 pp; reduced → species, fit A, +0.09 to +1.34 pp | #114I `summary.csv`, `summary.json` (`matched_contrasts`) |
| `sections/results.tex` B3 | fixed-state fugacity rise 2.00, 2.14, 3.66 and 3.16 kPa (K6, adjusted K6, K9, 3A), to 13.10 kPa in K9 and 11.12 kPa in 3A against entering gas at 9.88 and 10.90 kPa; bottom driving-force change at κ = 0.5902 at most 0.085 kPa; K9 0.43 kPa; K9 reduced → species +0.09 and +0.26 pp, multiplier +0.01 pp. The refitted multiplier changes the 3A bottom driving force by a further 0.052 kPa, so the 0.085 kPa statement is limited to the common multiplier | #114I `summary.json` (`fixed_rate_bottom_state_comparison`, `matched_contrasts`), `summary.csv` |
| `sections/results.tex` B4 | K9 exchange −0.112 pp and full draw +0.042 pp; 3A at 43.4 °C −0.47 pp, liquid RMSE 5.89 → 6.40 K, at 17 nodes per bed (the record's text gives −0.46 pp at 33 nodes) | #19B `attempts.csv` |
| `sections/results.tex` R14b, R14c, `sections/conclusion.tex` C2c | restate B1–B3; the earlier statements that the NCCC cases do not isolate the equilibrium bias or favor either set are limited to the one-bed cases | as above |

Left out of the article: cooler duties, the cooled two-bed 3C control and the axial minima of the driving force, which do not change a printed conclusion.

## eNRTL rate calibrations and wider NCCC cases — 2026-12-04

This pass adds the results of #118 and #117 on `main` (`f176deed`) to the article. Fit A, κ = 0.590 and all earlier one-bed, K6, K9 and 3A values are unchanged. It supersedes the N3, R16 and C5 statements of the 2026-12-02 section that the eNRTL liquids had no wetted-wall calibration of their own, and the F3 bounds printed there (0.0013 pp, 0.0003 K at κ = 0.5902), which are replaced by those at the calibrated multipliers. Article names differ from record names: "six-parameter eNRTL" is `local6` (`local_6param_packet_v1`), "two-bed" cases are 1D–4D, "reduced film" is `finite_rate_film` with the `epcsaft_free_co2` Henry basis, and "trace hydroxide reaction F3" is the Gondal channel.

Record abbreviations, relative to the repository root:
- **#118**: `analyses/enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/` — `README.md`, `dugas_summary.json`, `dugas_groups.csv`, `summary.csv`, `cases.csv`, `sensitivities.csv`.
- **#117**: `analyses/nccc_validation/results/runs/issue117_wider_nccc/` — `README.md`, `capture_and_loading_summary.csv`, `regime_summary.csv`, `temperature_taps.csv`, `refinement_and_certificates.csv`, `attempts.csv`, `case_inventory_and_inputs.csv`, `inputs/`.

| Article location | Values | Record |
|---|---|---|
| `main.tex` abstract | eNRTL 11.92/13.97 pp at κ = 0.5902; 3.96/3.86 pp at 5.3577/6.5747; 3.09/2.86 pp against 3.44 pp without 7C; two-bed MAE 5.67 pp, bias +4.26 pp | #118 `summary.csv`; #117 `regime_summary.csv` |
| `sections/methods.tex` E1, `tables/nccc_one_bed_case_scope.tex` (1D–4D) | Morgan et al. (2020) Table A1; 3D lean temperature blank in the source and set to 45.0 °C; 12 m continuous height | #117 `inputs/morgan2020_table_a1_2bed.csv`, `case_inventory_and_inputs.csv`, `run.py` |
| `sections/methods.tex` E1b, E1c, `tables/nccc_intercooled_scope.tex` (K4) | Akula et al. (2021) SI Tables S17 and S18, column 3; capture 78.10 % (gas side) and 70.86 % (liquid side) from Morgan et al. (2018, `Morgan2018a`); lower draw 2429.55/3343 = 0.72676; gas mole fractions from the molar feed 2.4605/1.8305/15.8588/1.3309 mol s⁻¹ (CO₂/H₂O/N₂/O₂) | #117 `inputs/akula_S17_S18_K4.csv`, `case_inventory_and_inputs.csv` |
| `sections/methods.tex` E2 | Tables C2 and C3; 8 taps per two-bed case, 32 in all | #117 `inputs/morgan2020_table_c3_2bed_taps.csv` |
| `sections/methods.tex` E3b | eNRTL species films start from the accepted #115 enhancement-factor profiles of the same liquid and grid; MA57 in the recalibrated eNRTL columns; 14 pairs with MUMPS agree within 1.6 × 10⁻¹⁰ pp and 1.0 × 10⁻⁹ K | #118 `README.md`, `cases.csv` (`linear_solver`), `seeds/`; #115F `README.md` |
| `sections/methods.tex` E3d, E3c (K4) | 2D reduced 65→129: +0.00062 pp, 0.0034 K; K4 reduced 17→33 per bed: −0.00167 pp, 2.330 K (liquid) at 17.77 m | #117 `refinement_and_certificates.csv` |
| `sections/methods.tex` E15, E15b | Gibbs–Duhem residual up to 0.10; same 48 settings, training groups, objective and transport inputs; rates sampled to 100; fit A and eNRTL differ together in activity model, calorics, density and speciation | #118 `README.md`, `run.py` (`RATES`) |
| `sections/methods.tex` E18b, `sections/results.tex` B1b, `sections/conclusion.tex` C2c | K4 species film unresolved: 17 nodes per bed rejected at 60 iterations (scaled residual 4.83 × 10³); two 33-node starts stopped at the 1,800 s limit; largest seed defect at the lean inlet | #117 `attempts.csv`, `README.md` |
| `tables/enrtl_calibration.tex` | κ, leave-one-group-out ranges, training slope error and flux RMSE, 0.496 holdouts | #118 `dugas_summary.json`, `dugas_groups.csv` |
| `sections/results.tex` N3, N4 | 9.08 and 11.14 times fit A; squared Henry ratios 5.95–8.99 and 7.26–11.00 over the six training states; group multipliers; slope shortfall at rate 100 of 47.7 and 43.1 % | #118 `dugas_groups.csv` (`group_best_multiplier`, `henry_ratio_squared`), `README.md` |
| `tables/enrtl_comparison.tex` (calibrated rows), `sections/results.tex` N5, N5b | MAE, bias and tap RMSE for 1C–7C (35 taps) and 1C–6C (30 taps); case errors 6C +9.44/+7.56 pp, 7C −9.16/−9.89 pp | #118 `summary.csv`, `cases.csv` (`arm` = `recalibrated`) |
| `sections/results.tex` N6 | F3 off ≤ 0.0150 pp, 0.0046 K over 1C–7C; 3C mesh ≤ 0.0061 pp, 0.0215 K; 0 of 590 bulk states outside the range 293.15–393.15 K, loading 0.05–0.6, unloaded MEA mass fraction 0.15–0.40 | #118 `sensitivities.csv`, `cases.csv`; `validated_domain` of the pinned `mea_enrtl` 0.1.0 packets |
| `tables/two_bed_capture.tex`, `sections/results.tex` W1–W3, `sections/conclusion.tex` C2d | capture, rich loading and tap RMSE of 1D–4D for both films; MAE 5.67/5.01 pp; loading errors +0.090, +0.044, +0.021, −0.014; 28 of 32 taps below the species-film curve in each phase, means +3.32/+2.57 K | #117 `capture_and_loading_summary.csv`, `regime_summary.csv`, `temperature_taps.csv` |
| `tables/intercooled_capture.tex` (K4), `sections/results.tex` B1b | reduced film, 33 nodes per bed: 82.58 %, +4.48/+11.72 pp, rich loading 0.545, duties 14.85/4.08 kW | #117 `capture_and_loading_summary.csv` |
| `sections/results.tex` R14d | species film with fit A: bias +2.27, +4.26 and +13.72 pp; loading bias −0.016, +0.035 and +0.066, over 7, 4 and 3 plant cases (K6 once at 0.347; K4 excluded) | #117 `regime_summary.csv` |

Left out of the article: the four #117 figures, the K4 trial states and feed brackets, the driving-force minima, the Dugas flux figure and the MUMPS replay values, which do not change a printed conclusion.
