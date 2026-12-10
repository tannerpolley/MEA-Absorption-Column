# Species-resolved eNRTL reactive films on NCCC 1C–7C

The twelve-state column uses #21 direct molar feeds, wet PC-SAFT vapor, 96 film cells, 33 axial nodes for 1C–5C and 65 for 6C–7C. The reference is the #21 Fit A replay on Engine 38fba6d4. Zhang and Local6 use the pinned mea_enrtl 0.1.0 wheel. Cases share the Luo neutral and #112 ion transport inputs, Putta forward channels and the Dugas multiplier 0.5902. Each eNRTL species solve starts from its own accepted enhancement-reference profile with matched feed, grid, wheel and preset.

| Liquid | Gondal | Cases | Taps | Capture MAE (pp) | Liquid tap RMSE (K) | Vapor tap RMSE (K) | Film wall time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fit A | On | 7 | 35 | 3.337 | 9.199 | 10.396 | 829.4 |
| Local6 | Off | 7 | 35 | 13.971 | 7.663 | 8.987 | 127.1 |
| Local6 | On | 7 | 35 | 13.970 | 7.663 | 8.987 | 136.7 |
| Zhang | Off | 7 | 35 | 11.916 | 7.685 | 8.922 | 146.7 |
| Zhang | On | 7 | 35 | 11.915 | 7.686 | 8.922 | 186.1 |

Both eNRTL liquids underpredicted capture in all seven cases. Fit A gave the lowest capture MAE, while both eNRTL liquids gave lower temperature RMSEs in each phase. Capture errors are percentage points, phase-specific tap RMSEs are kelvin, and species wall times are summed seconds excluding seeds. The shared 0.5902 Dugas rate multiplier was calibrated to Dugas wetted-wall data using Fit A VLE and CO₂ activity (`analyses/species_film/README.md`); Zhang and Local6 inherited it without refitting, so their 11.92 and 13.97 pp capture MAEs are conditional on that kinetic choice as well as liquid calorics, density and film speciation. The six-species films use correlation density with true molar density equal to apparent density divided by the apparent/true mole ratio. The interface uses the wheel's mixed-solvent CO₂ fugacity. Aqueous-reference activity differences drive reaction affinities and solute diffusion. The eNRTL liquid uses the Part A VLE-derived loading heat and a formation-enthalpy reference aligned with the wet gas. The twelve-state comparison therefore changes liquid calorics, density, film speciation and kinetic-calibration consistency together. On the main eNRTL grids, 0 of 590 retained bulk states fell outside the wheel's validated range. Fit A retains its solved-state density and native enthalpy.

For the trace hydroxide kinetic prefactor, R1 is converted to the molality standard and divided by R5. The closure uses the ideal molal MEA-to-protonated-MEA ratio and the wheel water activity. Water mass concentration converts molality to mol/m³. Hydroxide is absent from the six-species inventories. The off runs set only its forward channel to zero, keeping the two independent stoichiometric directions and the charge and elemental certificates.

`sensitivities.csv` compares Gondal on/off against 0.05 percentage points capture and 0.1 K at the taps. It also reports the 3C grid checks. `cases.csv` gives the column residual, water-inclusive C/H/N/O flux defects, omitted cation balance, charge and zero-current checks. `attempts.csv` retains seed and film timings, incomplete attempts and any returned residual. The corresponding attempt directories preserve solver artifacts. A blank residual means that the interrupted worker returned no endpoint residual.

Across 14 paired case/model comparisons, disabling Gondal changed capture by at most 0.0012 percentage points, liquid taps by 0.0002 K and vapor taps by 0.0002 K. The largest scaled omitted balance, charge, zero-current or elemental defect over the retained films was 1.7e-07. Accepted seed records have wall times of 16–405 s, including the 2C Zhang record recovered after its original verification timeout.

| Liquid | Axial nodes | Film cells | Δ capture (pp) | Max Δ liquid tap (K) | Max Δ vapor tap (K) |
| --- | --- | --- | --- | --- | --- |
| Local6 | 33 | 192 | 0.009997 | 0.001275 | 0.00127 |
| Local6 | 65 | 96 | 0.008995 | 0.01233 | 0.01335 |
| Zhang | 33 | 192 | 0.009097 | 0.001247 | 0.001244 |
| Zhang | 65 | 96 | 0.009292 | 0.01556 | 0.01669 |

The 3C Zhang benchmark took 130 s for the matched seed and 43 s for the 33-node, 96-cell film. It predicted 72.78% capture with a scaled column residual of 1.53×10⁻⁹. The Fit A 3C replay retained identical iterate, residual and sparse Jacobian hashes over 35,475 variables (see `verification/`).

The original Local6 1C feed-initialized solve returned a scaled residual of 0.0922 after 60 iterations. Source continuation from the same feed reduced the residual to 9.23×10⁻⁹ in 39 s at full transfer. For Zhang 6C both ends of the original [0, 0.5] interface log-loading bracket returned negative flux residuals (−0.2420 and −0.06448). The first attempt to widen only the transport declaration stopped at input validation. Applying [0, 1.5] to both the case and transport declarations gave an accepted seed at the same feed with a residual of 1.70×10⁻⁸. For 7C Local6 the earlier worker reached physical verification before its wall limit and for 7C Zhang it stopped in the global solve. The Zhang 2C checkpoint retained a converged profile with residual 3.41e−8 from an earlier run recorded before `enrtl_wheel_sha256` was stamped pre-worker; independent native-grid verification explicitly recertified it against the full discrete equations on the pinned `mea_enrtl-0.1.0` wheel (`3.41e-8`) without repeating its solve.

Reproduce from the [archive checkout](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/enrtl_comparison/issue127-pre-cleanup/analyses/enrtl_comparison/results/runs/issue115_species_film) with the path to `run.py`, single-thread BLAS and OpenMP, using `--workers 1`. Select `--no-gondal` for the paired kinetic comparison or `--cases 3C --nodes 65` for the axial check. Run `summarize.py` to regenerate tables.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

The [endpoint recertification helper](../../../scripts/issue115_species_film/recover.py) reads the retained equation and wheel identities.
