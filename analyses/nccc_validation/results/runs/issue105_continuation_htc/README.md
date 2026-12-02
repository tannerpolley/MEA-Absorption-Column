# Case 7C equilibrium continuation and finite liquid heat resistance

All four full-amplitude probes converged on the 33-node reduced-film graph. The monotone Aronu linear-pressure variant gave the largest equilibrium-only peak shift, from 5.12 m and 76.62 °C to 4.67 m and 73.64 °C. Provisional PAS lowered capture by 5.38 percentage points and shifted the peak to 4.90 m and 75.12 °C. Finite liquid heat resistance moved the peak to 3.87 m and the hottest sampled tap to 3.6 m. That tap still exceeded Morgan Table C2 by 15.6 K.

| Run | Capture (%) | 0.0 m (°C) | 1.2 m (°C) | 2.4 m (°C) | 3.6 m (°C) | 4.8 m (°C) | Peak (°C @ m) | Water-flux zero (m) | Scaled residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Morgan Table C2 | — | 54.9 | 51.4 | 54.7 | 58.2 | 51.2 | 58.2 @ 3.6 (highest tap) | — | — |
| Fit A hot | 70.46 | 53.8 | 69.4 | 73.0 | 75.0 | 76.3 | 76.62 @ 5.12 | 5.18 | 5.13e-11 |
| Aronu log pressure | 68.04 | 53.8 | 69.6 | 72.8 | 74.4 | 75.4 | 75.44 @ 4.90 | 5.01 | 1.71e-11 |
| Aronu linear pressure | 66.99 | 53.9 | 69.7 | 71.9 | 73.0 | 72.9 | 73.64 @ 4.67 | 4.68 | 2.45e-11 |
| PAS continued | 65.09 | 53.8 | 68.9 | 72.1 | 73.9 | 75.1 | 75.12 @ 4.90 | 4.91 | 3.18e-8 |
| PAS direct | 65.09 | 53.8 | 68.9 | 72.1 | 73.9 | 75.1 | 75.12 @ 4.90 | 4.91 | 4.81e-9 |
| Finite liquid heat resistance | 77.69 | 54.8 | 68.0 | 71.8 | 73.8 | 69.9 | 73.98 @ 3.87 | 4.17 | 1.53e-8 |

Position is measured upward from the gas inlet. Model taps are interpolated from the bulk-liquid profile. Model peaks are nodal maxima on the retained grid. The water-flux zero is linearly interpolated from the evaporation-to-condensation sign change. The liquid-tap RMSE was 17.75 K for Fit A, 17.37 K for log-pressure Aronu, 16.26 K for linear-pressure Aronu, 16.88 K for PAS and 15.24 K for finite liquid heat resistance. The Aronu linear-pressure arm gave the coolest peak. Heat resistance gave the largest downward shift and highest capture.

[Profiles](profiles.png) compare the converged endpoints on the same axes. The [CSV](summary.csv) and [JSON](summary.json) include both phases at the taps, differences from Morgan, balance closure, and all retained solve outcomes.

## Basis and continuation

All cases used the retained Case 7C feed, packing, height, 33-node nonuniform grid, trapezoidal balances, Fit A transport and physical state bounds. The scaled residual target was the archived solver tolerance of 1e-7. The starting profile was the accepted [Fit A hot result](../issue105_thermal_wave_probe/attempts/fit_a_hot/result.json). Each attempt retains the resolved inputs, seed and its digest, scales, initial equation defects, solver log and returned defects. The hashes and original paths for retained shared inputs are listed in [provenance.json](provenance.json).

- **Aronu.** The inherited [thermal-wave harness](../issue105_thermal_wave_probe/run.py) merges inverted replicate knots before monotone PCHIP in log pressure versus loading. It converts the tabulated pressure to fugacity using the bulk vapor CO₂ fugacity coefficient. The ramped bulk correction affects only the CO₂ gas-film equation, with Fit A governing outside the common measured region. The labels refer to interpolation between temperatures. The two variants interpolate `ln(p)` in `1/T` or `p` in `T`, respectively. [Aronu and Jou source receipt](../issue105_thermal_wave_probe/inputs/vle_provenance.json).
- **PAS.** Intermediate datasets linearly interpolate the 16 changed numeric native coefficients on the common Fit A/PAS basis. Reaction definitions, ideal-gas calorics, gas inputs, and Case 7C transport remain on that basis. Amplitude one resolves the exact archived [provisional PAS thermodynamics inputs](../../../../species_film/results/runs/issue114_pas_dugas/pas_thermodynamics.json). A second solve applied those parameters directly from Fit A, and its capture and taps agreed with the continued endpoint at the printed precision.
- Both Aronu variants and PAS accepted each of 0.25, 0.50, 0.75 and 1.00. The driver bisects a failed increment down to 1/64. These three paths required no subdivision. Each solve had a 100 s hard process limit and a 75 s iteration callback stop threshold. The four-iteration finite-resistance run hit the soft stop with a 2.93e-4 scaled defect, dominated by a 0.283 W gas-energy cell defect. Its native exact Jacobian evaluations took 49.1 s and residual evaluations took 20.4 s. The retained iterate had already stabilized the reported digits and was used to restart the same equations. One further iteration yielded the accepted endpoint. Earlier PAS input preflight logs record a script error where nonnumeric coefficient declarations had no `value` field. The corrected script keeps those declarations and interpolates numeric coefficient magnitudes.

## Finite liquid heat resistance

The production residual sets the interface temperature to the liquid bulk temperature (T_L). It uses one gas-to-liquid total energy flux (Q) per wetted area, with positive (J_i) from gas to liquid for CO₂ and water. Heat and mass cross the interface with the following shared total energy flux, using the same native enthalpy reference in both phases.

```text
Q = h_G (T_G − T_i) + Σ_i J_i h̄_G,i
Q = h_L (T_i − T_L) + Σ_i J_i h̄_L,i

h_L (T_i − T_L) = h_G (T_G − T_i) + Σ_i J_i (h̄_G,i − h̄_L,i)
```

(J_i) is in mol m⁻² s⁻¹ and the phase partial enthalpies are in J mol⁻¹. (Q) and each term are in W m⁻². (h̄_G) is evaluated at the bulk vapor state as in production. (h̄_L) is the Engine derivative of reacting-liquid extensive enthalpy with respect to the apparent feed at bulk liquid temperature and pressure. Its difference from (h̄_G) accounts for absorption and condensation heat. Positive CO₂ absorption releases heat on this basis. Water evaporation has negative (J_{H₂O}) and removes heat.

The probe eliminates (T_i) using the liquid-side equation and enforces the gas-side equation in the column residual. Its resistance amplitude (r) sets (T_i = T_L + r (Q-Σ J_i h̄_{L,i})/h_L), recovering the production limit at (r=0) and the physical coefficient at (r=1). The native equilibrium fugacity is reevaluated at (T_i) for CO₂ at the retained interface loading and for water at the retained bulk loading. The liquid transport, reaction and reduced-film conductance continue to use (T_L). This is a lumped thermal-resistance probe with a temperature correction to interfacial equilibrium. It does not resolve heat release and composition through the reacting liquid film.

The penetration analogy uses the same exposure time (t_c) for the liquid thermal and molecular diffusion problems. For a step at a semi-infinite liquid surface the instantaneous gradient scales as (1/√(πDt)). Averaging over (0<t<t_c) gives (k_L=2√(D_L/(πt_c))) and (h_L=2ρ_Lc_{p,L}√(α_L/(πt_c))), so the exact implemented formula is

```text
α_L = k_th / (ρ_L c_p,L)                  [m² s⁻¹]
h_L = ρ_L c_p,L k_L sqrt(α_L / D_L)      [W m⁻² K⁻¹]
```

(k_L) is the unenhanced liquid CO₂ mass transfer velocity (m s⁻¹). (D_L) is the same bulk liquid CO₂ molecular diffusivity (m² s⁻¹) used with (k_L) to define the production transport thickness. (ρ_Lc_{p,L}) (J m⁻³ K⁻¹) comes from the native solved-state mass density and the apparent-feed isobaric heat capacity. Equal exposure time is an analogy used to estimate heat transfer from the production (k_L) correlation. [Higbie, *The Rate of Absorption of a Pure Gas into a Still Liquid during Short Periods of Exposure*, Trans. AIChE 31 (1935), p. 365 ff.](https://books.google.com/books/about/The_Rate_of_Absorption_of_a_Pure_Gas_Int.html?id=qT3PAAAAMAAJ)

The conductivity estimate uses the Filippov binary mixing equation on CO₂-free MEA and water mass fractions, with 0.3000 and 0.6015 W m⁻¹ K⁻¹ for MEA and water and a coefficient of 0.72. This ambient unloaded-mixture proxy extrapolates to Case 7C composition, temperature, and CO₂ loading. The solved probe gave (k_{th}=0.469–0.474) W m⁻¹ K⁻¹, (α_L=1.23–1.28×10^{-7}) m² s⁻¹, (h_L=668–754) W m⁻² K⁻¹ and (T_i-T_L=-3.98) to (+3.32) K across the bed. [Ghasem, Abdul Rahim and Al-Marzouqi (2016), Table 2, Eq. (1), and §3.2](https://doi.org/10.15377/2409-983X.2016.03.01.2).

## Verification and use

Gas and liquid use the identical energy source with their opposite stream directions. The source equality is exact at every node. Across the converged endpoints, terminal CO₂ and water closure are below 1.1e-14 mol/s and terminal energy closure is below 5.3e-8 W. The finite-resistance endpoint closes the interface equation within 5.9e-7 W/m² and the maximum individual energy cell defect is 1.9e-5 W. [Focused result checks](check_results.log) verified the isothermal limit against production, native caloric derivatives against centered differences, the liquid transport thickness identity, endpoint closure and Aronu knot ordering. [Prior harness checks](check_aronu.log), [19 production tests](tests.log) and the [final Engine integration check](engine_integration.log) also passed.

These exploratory comparisons establish each hot-seed continuation endpoint on the 33-node reduced graph. The numerical evidence does not establish branch uniqueness, a 65-node or resolved-species-film result, measured liquid heat transfer, or an adopted PAS parameter set. The results await independent review and investigator promotion.

Engine `10b6a052768833e38cb6ee24ebe2098fa1dd5834` from the pinned ePC-SAFT 0.1.2 wheel. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Replay

Run from the repository root. The output path is a new directory within the repository. Set the machine's `EPCSAFT_HSL_LIBRARY` to reproduce MA57.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=analyses/nccc_validation/results/runs/issue105_continuation_htc
replay=.tmp_local/issue105_continuation_htc_replay
for arm in aronu_log_pressure aronu_linear_pressure pas; do
  uv run --frozen python "$d/solve.py" "$arm" --output "$replay"
done
uv run --frozen python "$d/solve.py" pas --output "$replay" --direct
uv run --frozen python "$d/solve.py" htc --output "$replay" --direct
uv run --frozen python "$d/solve.py" htc --output "$replay" --direct --label htc_restart \
  --seed "$replay/htc_direct/result.json"

uv run --frozen python "$d/summarize_runs.py"
uv run --frozen python "$d/check_results.py"
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```

The last three commands check the committed run records. The restart is needed when the first HTC solve hits its callback threshold.
