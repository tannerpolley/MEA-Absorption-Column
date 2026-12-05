# MEA absorber–stripper comparison within 393.15 K

This study compares reported Fit A (P0) and standalone PAS′ in a packed stripper battery and a simultaneous 90% capture process model. Results await independent scientific review. The operating basis is Issue #120 and its accepted [Part 2 design](https://github.com/tannerpolley/MEA-Absorption-Column/issues/120#issuecomment-7428111715).

## Model and numerical basis

The design sweep uses the matched NCCC 3C wet flue gas, a 6 m absorber, 30 wt% unloaded MEA, a 318.15 K lean inlet and a 12 m isobaric stripper with 0.59 m diameter. The stripper condenser fixes 313.15 K. The reference exchanger fixes a 10 K hot-end approach. Separate pilot calculations use the measured stripper pressure, rich solvent and inlet temperature. For 3C and 5C, the NCCC archive supplies absorber rich flow and composition, with the stripper temperature measured after the exchanger. K6 supplies the stripper rich flow and composition directly. For all three, the reported MEA fraction is used on the unloaded-solvent basis and reported rich flow is treated as loaded mass flow. K6 reports stripper outlet solvent temperature, so its temperature difference also includes uncertainty in the tap basis.

The battery solves the reflux mixer, packed column, kettle equilibrium and binary condenser together. The process adds the absorber, solvent circulation, cross-exchanger and makeup/trim balances. The duty objective divides reboiler heat by the net CO₂ product, with 1 GJ/t equivalent to 1 MJ/kg. Both columns use 17 cosine-clustered nodes per bed for sweeps and 33 for mesh checks. The reference closure uses the enhancement correlation with native interfacial fugacity. Selected checks pair the finite-rate absorber film with a five-point equilibrium-manifold stripper film.

Temperatures are bounded between 293.15 and 393.149 K, with IPOPT bound relaxation set to zero. The locked Engine's CO₂ ideal-gas caloric record starts at 298 K, so a trial below that bound can be refused by the caloric callback. The reboiler seed uses fugacities alone, which avoids an unnecessary caloric evaluation below 298 K during the bubble bracket. Accepted states require scaled equation residuals at most 10⁻⁷ and zero scaled bound violation. The independent certificates check external species and charge closure at 10⁻⁷, battery and plant enthalpy closure at the smaller of 1 W and 10⁻⁴ times reboiler duty, and the exchanger cold-end approach of at least 1 K. The plant ledger includes the isothermal rich-pump EOS enthalpy difference and any absorber intercooling. The rich-stream bubble-pressure difference diagnoses possible flashing at the cross-exchanger outlet.

The three reboiler duty terms partition the exact kettle balance at the reboiler temperature. Sensible heat raises the bottom liquid to that temperature. Water vaporization removes the boilup water at fixed CO₂ feed, and desorption removes the remaining boilup CO₂. The vapor enthalpy is split with native partial molar enthalpies of the boilup mixture. The order defines a bookkeeping convention for coupled mixture enthalpy. The sum is checked against the kettle duty.

The original four-gas transport source files are hash-pinned by retained absorber inputs. The binary vapor path therefore extends the shared column at the transport interface using the existing viscosity and conductivity laws in the zero-inert limit and the analytic binary Fuller coefficient. Four-gas transport readback retains bit-for-bit parity.

## Results and replay

### 150 kPa closed-loop comparison

| Model | Best sampled lean loading | Sampled duty (GJ/t CO₂) | Direct EO lean loading | Direct EO duty (GJ/t CO₂) | Circulation (mol MEA/s) | Rich loading |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 0.220000 | 4.073572 | 0.231896 | 4.035295 | 5.571 | 0.4991 |
| PAS′ | 0.200000 | 3.942702 | 0.199643 | 3.942659 | 5.162 | 0.4880 |

The direct comparison decreases lean loading by 0.03225 mol/mol and duty by 0.09264 GJ/t (2.30%) with PAS′. Both solutions are interior and improve on their corresponding sampled minima. A first P0 direct solve reached the upper loading bound at 4.98846 GJ/t, above a separately certified feasible point. A start from the accepted lower-loading branch located the lower-duty interior solution.

At the direct loadings, refining both columns to 33 nodes changes the P0 and PAS′ duties by −0.00033 and −0.00110 GJ/t. Replacing the enhancement closure with finite-rate absorption and the equilibrium-manifold stripper on that mesh gives 6.98060 and 6.60441 GJ/t, respectively. The paired film changes raise circulation and decrease the rich loadings on the same capture basis. The duty ordering survives those fixed-loading checks, while the magnitude of the difference and the optimal loading remain conditional on the film formulation.

At the 150 kPa optima, the rich exchanger outlet has an incipient vapor pressure 102.5 kPa above the process pressure for P0 and 139.1 kPa above it for PAS′. The enthalpy and second-law checks pass under the stipulated single-liquid flowsheet. An equilibrium plant at that pressure would start flashing at the rich outlet. The calculated duties therefore depend on the single-liquid exchanger and reflux-mixer assumption. The process model would need the actual rich-side backpressure and an explicit flash or equivalent pressure letdown to validate those duties as plant predictions.

### 175 kPa closed-loop comparison

| Model | Best sampled lean loading | Sampled duty (GJ/t CO₂) | Direct EO lean loading | Direct EO duty (GJ/t CO₂) | Margin below ceiling (K) |
|---|---:|---:|---:|---:|---:|
| P0 | 0.220000 | 3.893915 | 0.207870 | 3.857057 | 0.91335 |
| PAS′ | 0.220000 | 4.020824 | 0.172997 | 3.807553 | 0.50466 |

All 26 prescribed sweep points received accepted conservation and IPOPT certificates after continuation or staged recovery. The two 175 kPa direct loadings fall below the sampled interval and within the declared optimization interval. The sampled comparison favors P0 at lean loading 0.22, while the direct comparison at each model's best found loading favors PAS′ by 0.04950 GJ/t (1.28%). The rich-outlet bubble pressure exceeds the process pressure by 178.3 and 232.8 kPa at the P0 and PAS′ direct solutions.

At 175 kPa, the fixed-capture absorber is independent of the stripper pressure at fixed lean loading. Reusing the previously certified absorber state and rebuilding the stripper initialization at 175 kPa recovered the low-loading branch. The scaled Jacobians of the fixed-loading equations at 0.22 had smallest singular values of 0.00130 for P0 and 0.00116 for PAS′. The exact reduced duty gradients were positive for both, motivating continuation below the sweep endpoint within the direct optimization bounds. Initializing IPOPT with equality multipliers derived from the feasible fixed-loading state then recovered the lower-duty branch. Earlier higher-loading stationary or bound-active solutions remain in the ledger. These comparisons locate the best stationary points found on the tested branches.

At the preferred direct loadings, mesh refinement changes the duties by −0.00126 GJ/t for P0 and −0.00191 GJ/t for PAS′. The paired alternate films give 6.22348 and 6.28212 GJ/t, respectively, at those same loadings. The duty ordering reverses at 175 kPa. The four mesh comparisons pass the 0.02 GJ/t design target and the film comparisons show a distinct model dependence.

### NCCC standalone stripper comparison

| Case | Observed duty (kW) | P0 duty (kW) | PAS′ duty (kW) | Observed temperature (K) | P0 reboiler (K) | PAS′ reboiler (K) |
|---|---:|---:|---:|---:|---:|---:|
| 3C | 352.00 | 407.48 | 396.90 | 393.05 | 392.11 | 391.42 |
| 5C | 285.00 | 261.07 | 248.45 | 391.45 | 391.79 | 391.03 |
| K6 | 173.00 | 254.92 | 243.09 | 383.36 | 387.85 | 386.09 |

PAS′ lowers the predicted kettle duty in all three comparisons. It reduces the duty error for 3C and K6 and increases the underprediction for 5C. The three cases use measured lean loading as the simulation specification. The K6 observation is the stripper outlet solvent temperature.

Both models reached the measured 3C and 5C duties with packed-desorption certificates. The measured-duty K6 attempts did not yield a certified packed desorber. Even before reaching the 173 kW target, duty continuation produced well-closed kettle and battery balances at 231.51 kW for P0 and 231.40 kW for PAS′ with net packed-column CO₂ transfer toward the liquid. The vapor lost 0.02191 and 0.01557 mol/s CO₂ between its lower and upper boundaries, respectively. The desorption-direction gate rejected both solutions while preserving their primal states and conservation residuals.

### Retained results

Across the accepted reported comparisons, the maximum scaled equation residual is 5.8 × 10⁻⁸, all scaled bound violations are zero, and the largest absolute balance errors are 0.000257 W for the plant and 0.000129 W for the battery. The largest relative plant material error is 8.34 × 10⁻¹⁰ and the largest normalized charge defect is 3.8 × 10⁻¹⁴. The smallest cold-end exchanger approach is 4.06 K. The hottest reported solution is the 175 kPa PAS′ direct optimum at 392.64534 K, 0.50466 K below the reaction ceiling. The two 175 kPa optima were recovered in five IPOPT iterations from feasible starts with equality multipliers. Rejected continuation starts spent the largest share of run time in native node-property and derivative callbacks, while continuation on an already solved absorber branch reduced the number of trial states.

The [duty and ceiling figure](closed_loop_lean_loading_optimum.png), [axial profiles](stripper_profiles_p0_vs_pas_prime.png), [NCCC parity plot](nccc_stripper_parity.png), and [exchanger and film checks](hx_and_closure_sensitivity.png) have matching PDF exports.

The exact values and acceptance fields are in the [attempt summary](attempt_summary.csv), [optima](optima_summary.csv), [150 kPa sweep](closed_loop_sweep_150kPa.csv), [175 kPa sweep](closed_loop_sweep_175kPa.csv), [NCCC comparison](nccc_benchmark.csv), and [verification checks](verification_spot_checks.csv). The [axial profiles](stripper_profiles.csv) contain the plotted node values. Raw primal arrays, seeds, solver status, compressed logs, and rejected candidates are in `attempts/`. The [provenance record](provenance.json) records the qualified input and Engine identities.

Run each model from the checkout root with single-threaded numerical libraries and `EPCSAFT_HSL_LIBRARY` set to the local MA57 library. Run the PAS′ arm first and use its accepted 150 kPa center as the numerical seed for P0 with `--center-seed`. The seed does not change the selected thermodynamics in either column or any unit. The `--section pilot` and `--section sweep` selectors also allow one model's independent campaign slices to be run separately. `--section recover` uses smaller loading steps after a failed solve and retains its original candidate. Use `summarize.py` and `plot.py` in this directory to regenerate the tables and figures.

The initial P0 cold start is retained in `diagnosis/P0-cold`. The absorber initialization stalled with a scaled residual of 0.0172. The coupled solve then sent an interface loading to 82,858 mol/s CO₂ in liquid containing 16.56 mol/s MEA, where the native phase-amount Jacobian was ill-conditioned. A same-equation P0 solve initialized from PAS′ returned an accepted residual and balance certificate at the common center point.

A direct EO optimum is a stationary point of the discretized model and applies to the stated pressure and process settings. Mesh and film verification determine how much precision the comparison carries. The independent P0 and PAS′ differences combine their absorber and stripper thermodynamics. The larger qualified reaction interval still extends beyond older advisory fit-domain metadata, which the Engine may report as a warning.

The focused suite passed seven tests. The full suite passed 522 tests and nine subtests. The final Engine integration check passed. The repository check passed source, Engine, retained numerical and figure checks, then stopped because the Zotero export and the tracked bibliography snapshot differ. The checked snapshot has the same digest as the implementation base. The [check logs](checks/) retain the exact outputs.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
