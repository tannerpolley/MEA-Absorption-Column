# Species-resolved aqueous MEA film

The water-fixed finite-volume equations and acceptance limits are in [issue #113](https://github.com/tannerpolley/MEA-Absorption-Column/issues/113). Fit A uses Engine commit `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`, and dataset `MEA_A_196faf11`. The solute diffusion and forward kinetics are taken from [the retained input set](../rigorous_film_inputs/README.md).

Run the detailed-balance and conservation check from the project root.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python \
  analyses/species_film/scripts/check_equilibrium.py \
  analyses/species_film/results/runs/fit_a_equilibrium
```

The qualification grid uses one mole analytical MEA per Engine feed, the same basis as the fit-A equilibrium quotient study. It covers 30 wt% prepared MEA, 109.5 kPa, 313.15–350 K and 0.20–0.50 mol CO₂/mol MEA. The native reaction activity readouts supply the source-standard defects. The film preserves these defects under the activity conversion and projects them onto its finite-reaction basis. Equal-composition fluxes use the same mapped phase function for both sides of a face. In the forced cases each elemental flux is scaled by the sum of its stoichiometric inventory in the bulk solute diffusion scales. The record also gives elemental imbalances in dimensional units and relative to the interfacial CO₂ transfer.

Both preliminary feed-normalization checks are retained. With the equivalent one-kilogram water normalization, opposite-signed native R1 and R2 defects added in the OH channel. The 35-state maximum was 1.432 × 10⁻¹² against that run's 1.379 × 10⁻¹² limit. The difference is 5.24 × 10⁻¹⁴ in ln(Q/K). On the one-mole MEA normalization the same 35 physical states gave 1.329 × 10⁻¹² against 1.365 × 10⁻¹².

## Standalone verification and Dugas comparison

`scripts/check_film.py` verifies the neutral slab, two-resistance limit, and
Ha coth(Ha) on the film mesh. Its `3c` mode evaluates the two end states
from the retained #109 129-node baseline. It takes the liquid coefficient,
gas coefficient and vapor fugacity from that calculation, then evaluates
the species film using the Luo CO₂ diffusivity. Its `dugas --group i` and
`fast --group i` modes run the finite-rate mesh ladder and compare the fast
rates against the same transport equations with five independently imposed
equilibria. The inverse rate laws in fast mode express the same net
carbamate and hydroxide rates through algebraic source variables. The
equilibrium solve uses its own mesh. Additional near-surface grading
resolves the remaining half-cell resistance where the reference mesh
affects the equilibrium comparison. The run files preserve the early
high-rate probes with their fine-mesh conditioning defects.

Dugas (2009) §3.3.5 defines standard gas flow at 273.15 K and 101325 Pa.
Section 5.3.1 gives a 0.091 m contact height and 0.003852 m² wetted area.
Appendix C provides absolute-pressure inputs through the listed gauge
pressure plus one atmosphere, wet gas flow and wet CO₂ partial pressures.
The listed gas coefficient is in mol/(m² s Pa). The program interpolates
the standalone flux as a function of gas CO₂ partial pressure, integrates
the gas material balance with constant nitrogen and water flow, and
predicts outlet pressure and area-average flux. It uses the reported wet
gas CO₂ partial pressure in the gas-side driving force. The reported
equilibrium pressure is a separate comparison.
[Dugas dissertation](https://sites.utexas.edu/rochelle/wp-content/uploads/sites/3310/2015/02/Dugas-2009-Carbon-Dioxide-Absorption-Desorption-and-Diffusion-in-Aqueous-Piperazine-and-Monoethanolamine.pdf)

The mesh basis specified in #113 uses Appendix C's reported
`product_kl_m_s` in `D_CO2 / kl`. Dugas §5.1.1.5 derives this coefficient
from a reactant/product diffusivity. It serves here as a thickness proxy
and contributes to the interpretation of the effective multiplier.
The dimensional forward rates use Putta I and Gondal 25b at the fit-A
true bulk concentrations. The corresponding activity coefficient
products are frozen at each matched bulk state. A unique conversion of
the literature fit to activities at its source conditions remains
unresolved because the retained kinetics cover ranges of conditions
and lack row-specific source thermodynamic states. The multiplier is
conditional on this mapping, the specified liquid thickness, and the
Luo and ionic diffusivities.

`scripts/calibrate_dugas.py` runs the loss profile with the six training
groups and conditionally estimates the common multiplier. Positive
multipliers are sampled on a logarithmic scale, including refinement
around the minimum. The profile interval uses the 36 RMS-standardized
residuals under an independent, common-variance error model. The
leave-one-training-group-out estimates assess sensitivity to the choice
of group. Both optima are reevaluated at fixed multiplier on the training
and held-out pressure settings. The primary fit uses the loaded MD
anchors for protonated MEA and carbamate. The ion sensitivities keep the
bounded multiplier fixed across both global scale changes and the
corrected dilute conductivity references for that ion pair.

`scripts/compare_dugas.py` evaluates the existing reduced finite-rate
equation with ePC-SAFT Henry on the matched fit-A bulk basis, then
computes the grouped slopes, zero crossings, flux errors and numerical
acceptance values. The fitted 24-to-48 comparison also increases
pressure samples, while the 48-to-96 comparison uses the same pressure
samples. Every slope and zero crossing uses a separate linear fit
against the same six measured wet inlet pressures. The calibration
and held-out comparisons are conditional predictions. The slab,
conservation, and mesh checks are numerical verification.

The [calibration profile](results/runs/dugas_calibration/profile.json)
and [comparison](results/runs/dugas_calibration/comparison.json) retain
the fit and numerical checks. The [row predictions](results/runs/dugas_calibration/predictions.csv)
retain the signed fluxes and calculated wet outlet pressures.

The bounded solution hits ⅓. The unrestricted sampled-profile minimum
is 0.322, and its conditional 95% interval is 0.176–0.564. The
holdout normalized RMSE is 1.035 and 1.032 at the two optima. The
unadjusted value is 1.154 and the reduced-film value is 1.223. In
dimensional units the bounded holdout RMSE is 0.001544 mol/(m² s),
compared with 0.001513 for unadjusted rates and 0.001605 for the
reduced film. At loading 0.496, fit-A equilibrium fugacities are 1473
and 7289 Pa at 313.15 and 333.15 K. Dugas reports equilibrium partial
pressures of 4216 and 16157 Pa. Both are on the pressure basis used for
the gas-side comparison. These flux predictions await independent
review.
