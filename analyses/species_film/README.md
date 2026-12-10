# Species-resolved aqueous MEA film

The finite-volume equations and acceptance limits are in [issue #113](https://github.com/tannerpolley/MEA-Absorption-Column/issues/113). Fit A uses Engine commit `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`, and dataset `MEA_A_196faf11`. The solute diffusion and forward kinetics use [the retained input set](../rigorous_film_inputs/README.md).

The activity-gradient law uses $D_{i,\mathrm{Fick}}/\Gamma_i$ for
molecular CO₂ and free MEA, with
$\Gamma_i=\partial\ln a_i/\partial\ln c_i$ evaluated at the
current film bulk state. The pressure-closed derivative adds only species
$i$ at fixed temperature, pressure and amounts of the other species.
Luo et al. (2015) use $D_{\mathrm{CO_2}}$ with a concentration gradient
in Eqs. 40 and 42 and take the MEA mutual diffusivity from Snijder
et al. (1993). The six [#112 ionic inputs](../rigorous_film_inputs/transport/ionic_diffusivities.json)
are tracer and mobility estimates and enter the activity-gradient law
directly. The film thickness and flux scales retain the supplied Fickian
CO₂ value. [Luo et al. (2015)](https://doi.org/10.1016/j.ces.2014.10.013)
[Snijder et al. (1993)](https://doi.org/10.1021/je00011a037)

The film balances stationary-frame solute flux. At each face the
convective contribution is $c_iN_{\mathrm{H_2O}}/c_{\mathrm{H_2O}}$.
Hydrogen conservation determines the water flux from the interfacial
water flux. The independent conservation check integrates the water
source from the reaction rates and includes it in the elemental fluxes.
The column uses its evaporation closure at the surface. The Dugas runs
use the fixed gas water flow and zero interfacial water flux.

## Corrected Dugas fit and numerical checks

The [slope profile](results/runs/transport_basis/dugas_slope/profile.json)
gives 0.5902× for both the constrained and unrestricted fits. Leaving
out one training group gives 0.5137–0.6964×. The
[frozen holdout predictions](results/runs/transport_basis/dugas_slope/comparison.json)
at loading 0.496 differ in slope by +12.9% at 40 °C and −45.0%
at 60 °C. The earlier water-fixed slope fit gave 0.5843× and
0.5087–0.6877×.

| Loading (mol CO₂/mol MEA) | 40 °C group multiplier | 60 °C group multiplier |
|---|---:|---:|
| 0.252 | 1.849× | 0.791× |
| 0.351 | 0.550× | 0.522× |
| 0.432 | 0.357× | 0.605× |
| 0.496 (holdout diagnostic) | 0.347× | 30×, highest sampled |

The training group multipliers fall with loading at 40 °C.
At 60 °C the multiplier falls through loading 0.351, then rebounds
at 0.432. At the 60 °C holdout, 30× still underpredicts the measured
slope by 35.4%. The common multiplier uses the six training groups.

The [group 7 grading probe](results/runs/transport_basis/fast7_diagnosis.json)
reproduced the sensitivity of the carbonate balance to the smallest
face spacing at a fixed rate factor of $4\times10^6$. Increasing the
shortest spacing from 1.95 to 7.12 pm cut the scaled residual from
$8.36\times10^{-7}$ to $1.93\times10^{-7}$ while changing the maximum-drive
surface flux by $1.45\times10^{-7}$ mol m⁻² s⁻¹. Dividing the differences
of nearly equal log activities by the original spacing amplified
roundoff in the first cell. The corrected model uses a fixed grading
factor of $4\times10^5$ for both finite-rate factors in the group 7
comparison. The [maximum residual](results/runs/transport_basis/fast_comparison.json)
is $3.98\times10^{-7}$ and the residual at the original 38,452 Pa
failure is $3.02\times10^{-7}$, against $10^{-6}$. Across the six wet
settings the last-decade, fast-grid, and independent equilibrium
RMS flux differences are $1.58\times10^{-4}$, $8.82\times10^{-7}$,
and $7.73\times10^{-5}$ mol m⁻² s⁻¹ against $1.96\times10^{-4}$.
The [independent equilibrium meshes](results/runs/transport_basis/fast_equilibrium/equilibrium_7.jsonl)
also meet the flux and residual limits. The
[overgraded equilibrium attempt](results/runs/transport_basis/fast/fast_7.jsonl)
reached $1.35\times10^{-6}$ and is retained alongside the accepted
reference.

The [forced conservation cases](results/runs/transport_basis/equilibrium/checks.json)
give maximum scaled omitted balance, charge, current, and elemental
defects of $8.92\times10^{-10}$, $3.02\times10^{-16}$,
$1.77\times10^{-18}$, and $9.26\times10^{-10}$, all against $10^{-6}$.

To replay the checks from the project root, use a new directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=analyses/species_film/results/runs/transport_basis_replay
mkdir -p "$run/equilibrium"
timeout 85 uv run --frozen python analyses/species_film/scripts/check_film.py "$run/reaction_off" analytic >"$run/reaction_off.log" 2>&1
timeout 100 uv run --frozen python analyses/species_film/scripts/check_equilibrium.py "$run/equilibrium" >"$run/equilibrium.log" 2>&1
timeout 160 uv run --frozen python analyses/species_film/scripts/check_film.py "$run/fast" fast --group 7 --fast-factor 4e6 --fast-cells 24 --mesh-factor 4e5 >"$run/fast.log" 2>&1
timeout 220 uv run --frozen python analyses/species_film/scripts/check_film.py "$run/fast_equilibrium" equilibrium --group 7 >"$run/fast_equilibrium.log" 2>&1
```

The qualification grid uses one mole analytical MEA per Engine feed, the same basis as the fit-A equilibrium quotient study. It covers 30 wt% prepared MEA, 109.5 kPa, 313.15–350 K and 0.20–0.50 mol CO₂/mol MEA. The native reaction activity readouts supply the source-standard defects. The film preserves these defects under the activity conversion and projects them onto its finite-reaction basis. Equal-composition fluxes use the same mapped phase function for both sides of a face. In the forced cases each elemental flux is scaled by the sum of its stoichiometric inventory in the bulk solute diffusion scales. The record also gives elemental imbalances in dimensional units and relative to the interfacial CO₂ transfer.

Both preliminary feed-normalization checks are retained. With the equivalent one-kilogram water normalization, opposite-signed native R1 and R2 defects added in the OH channel. The 35-state maximum was 1.432 × 10⁻¹² against that run's 1.379 × 10⁻¹² limit. The difference is 5.24 × 10⁻¹⁴ in ln(Q/K). On the one-mole MEA normalization the same 35 physical states gave 1.329 × 10⁻¹² against 1.365 × 10⁻¹².

## Standalone verification and Dugas comparison

`scripts/check_film.py` verifies the neutral slab and ideal two-resistance
limit. Ha coth(Ha) checks the mesh for an ideal pseudo-first-order slab.
The [assembled reaction-off check](results/runs/transport_basis/reaction_off/analytic.json)
retains R1, R3 and R5 with a signed small gas drive and zero finite-rate
multiplier. At 313.15 K, 109.5 kPa, loading 0.252 and 7 molal MEA,
the fixed-background CO₂ factor is 0.999999 and the corresponding
independently differenced $df/dc$ is 2180.27 Pa m³/mol.
The MEA factor is 1.18722. A derivative along the equilibrated loading
path gives 0.917797 and 2001.04 Pa m³/mol because the perturbation includes
re-speciation. This slope in the two-resistance formula reproduces the
[earlier normalized difference of 0.078401](results/runs/reaction_off/analytic.json).
Using the fixed-background derivative gives a maximum normalized
flux error of $1.48\times10^{-8}$ against $10^{-6}$.
See the [decision on #113](https://github.com/tannerpolley/MEA-Absorption-Column/issues/113#issuecomment-7295364134).
The script’s
`3c` mode evaluates the two end states
from the retained #109 129-node baseline. It takes the liquid coefficient,
gas coefficient, vapor fugacity and water flux from that calculation, then evaluates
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
conditional on the fit-A VLE and CO₂ activity, Luo D_CO₂, the named ionic
mobility variant, the activity-basis mapping, and the liquid thickness.

`scripts/calibrate_dugas.py` runs the loss profile with the six training
groups and conditionally estimates the common multiplier. Positive
multipliers are sampled on a logarithmic scale, including refinement
around the minimum. The raw-flux profile interval is conditional on the
fit-A equilibrium offset. Its independent, common-variance error model
treats the 36 RMS-standardized residuals as independent. The residuals
are correlated within loading–temperature groups, so the interval is
too narrow. The leave-one-training-group-out estimates assess
sensitivity to the choice of group. Both optima are reevaluated at fixed multiplier on the training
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
conservation, and mesh checks are numerical verification. The saved reduced
Dugas requests and the original seven-case campaign requests use the Engine
identity in their Fit-A declaration. Use that recorded wheel and compatible
source revision for historical solver replay.

The [calibration profile](results/runs/dugas_calibration/profile.json)
and [comparison](results/runs/dugas_calibration/comparison.json) retain
the fit and numerical checks. The [row predictions](results/runs/dugas_calibration/predictions.csv)
retain the signed fluxes and calculated wet outlet pressures.

The bounded solution hits ⅓. The unrestricted sampled-profile minimum
is 0.322, and its conditional 95% interval is 0.176–0.564. The
holdout normalized RMSE is 1.035 and 1.032 at the two optima. The
unadjusted value is 1.154 and the reduced-film value is 1.223. The reduced
film uses a correlation D_CO₂ 2.6–4.8 times Luo's D_CO₂ and Luo kinetics.
The species-resolved film uses Putta I for the two carbamate channels.
The comparison reflects these input differences as well as the film
equations. In dimensional units the bounded holdout RMSE is 0.001544 mol/(m² s),
compared with 0.001513 for unadjusted rates and 0.001605 for the
reduced film. At loading 0.496, fit-A equilibrium fugacities are 1473
and 7289 Pa at 313.15 and 333.15 K. Dugas reports equilibrium partial
pressures of 4216 and 16157 Pa. Both are on the pressure basis used for
the gas-side comparison.


### Earlier water-fixed slope-only fit

The [slope-only profile](results/runs/dugas_slope/profile.json) fits each
Dugas group against its own zero crossing. It minimizes the mean squared
relative slope error over the six training groups. The bounded and
unrestricted optima are both 0.5843×. Omitting one training group at a
time gives 0.5087–0.6877×, the stated uncertainty range. The column uses
the common 0.5843× multiplier with the loaded MD mobility variant.
The [holdout slopes](results/runs/dugas_slope/comparison.json) at loading
0.496 differ by +13.1% at 313.15 K and −44.5% at 333.15 K.

| Loading (mol CO₂/mol MEA) | 313.15 K | 333.15 K |
|---|---:|---:|
| 0.252 | 1.846× | 0.785× |
| 0.351 | 0.548× | 0.515× |
| 0.432 | 0.355× | 0.580× |
| 0.496 (holdout diagnostic) | 0.341× | 30×, highest sampled |

From loading 0.252 to 0.432, the group-optimal multiplier falls at both
temperatures. At 333.15 K the decrease is followed by a small rebound at
0.432. At loading 0.496 and 333.15 K, even 30× underpredicts the measured
slope by 34.8%. The holdout diagnostics do not enter the common fit.

### Earlier water-fixed fast-rate verification

The fast-limit check requires each solve to meet the 10⁻⁶ scaled residual
limit along with the conservation and flux checks. The 48-cell,
4 × 10⁶ rate-factor solve for group 7 at 38,452 Pa returns a scaled residual
of 1.820 × 10⁻⁶. Its flux comparisons meet the group limits. The admissible
group-7 candidate has a lower scaled residual and its fast-rate flux
differences exceed the limits. Group 7 remains open.
[Fast-rate run](results/runs/fast_limit_refined/fast_7.jsonl) ·
[Comparison](results/runs/dugas_calibration/comparison.json)


## Corrected Case 3C column

The [corrected Case 3C results](results/runs/transport_basis/summary.json)
retain the mesh comparisons, temperature taps, cost and conserved fluxes
on the same fit-A and wet-inlet basis as the earlier runs.

| Axial nodes / film cells | Capture (%) | Error against 89.50% measured (pp) |
|---|---:|---:|
| 33 / 96 | 88.4885 | −1.0115 |
| 65 / 96 | 88.4934 | −1.0066 |
| 33 / 192 | 88.4920 | −1.0080 |

At 65 nodes and 96 cells the corrected capture is 0.5920 points
below the earlier 89.0854% and 1.6678 points above the 129-node
reduced reference of 86.8256%. Case 3C is a column prediction with the
Dugas multiplier held fixed. Refining from 33 to 65 nodes changes
capture by 0.00487 points and the largest temperature tap by 0.0191 K.
Refining from 96 to 192 film cells changes capture by 0.00344 points
and the largest tap by 0.00072 K. Both pass the limits of 0.01 points
and 0.1 K. The 65-node film run took 368.3 s. Including its 197.3 s
reduced seed gives 565.6 s, or 2.87× the matched reduced solve.

The stationary-frame 65-node run gives maximum scaled omitted balance,
charge, current and water-inclusive elemental flux defects of
$3.28\times10^{-9}$, $3.86\times10^{-12}$, $1.32\times10^{-16}$,
and $3.16\times10^{-9}$, against $10^{-6}$. At 33 nodes and 96
cells the joint lower and upper ionic mobilities give 86.0548% and
89.2339% capture. The 3.1791-point span measures sensitivity to the
combined mobility estimates and exceeds both mesh effects.

## Earlier water-fixed Case 3C column

The column solves the bulk balances and every species-film cell in one
trapezoidal collocation problem. It uses the Case 3C fit-A Engine wheel,
wet inlet flows, solved-state hydraulic density, and the matched reduced
film’s gas coefficient, liquid coefficient, interfacial area and heat
closure. The reduced reference uses ePC-SAFT free-CO₂ Henry. Its accepted
profile seeds the species film and sets the fixed film grading at each
axial node. The column retains the separate evaporation and energy
balances. The convection variant restores stationary-frame solute flux
using the water flux inferred from hydrogen conservation. The numerical
check independently integrates the water source from the solved
reaction rates and verifies the elemental fluxes.

To replay the corrected 33-node baseline from the repository root, use a
new output directory.

```bash
case_runs=analyses/species_film/results/runs/three_c_replay
fit=analyses/species_film/results/runs/transport_basis/dugas_slope/profile.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$case_runs"
uv run --frozen python analyses/species_film/scripts/column_3c.py "$case_runs/reduced_n33" --nodes 33 --reduced >"$case_runs/reduced_n33.log" 2>&1
uv run --frozen python analyses/species_film/scripts/column_3c.py "$case_runs/species_n33_m96" --nodes 33 --cells 96 --calibration "$fit" >"$case_runs/species_n33_m96.log" 2>&1
```

The [3C results](results/runs/three_c_fit_a/summary.json) include the exact
capture, five temperature taps, scaled residuals and elapsed times. The
end-to-end species-film time includes the matched reduced solve required
to generate its seed. The two mobility cases apply the reciprocal and
direct [species-specific factors](../rigorous_film_inputs/transport/ionic_diffusivities.json)
to all six ions together. The Dugas multiplier remains fixed in every
column run.

The 33-node, 24-cell prototype predicted 89.0120% capture at 1.46 times
the reduced runtime, including the seed. The 24-to-96-cell change at
33 nodes was 0.0710 percentage points. Refining from 96 to 192 cells
changed capture by 0.0035 points. At 96 cells, refining from 33 to 65
axial nodes changed capture by 0.0024 points and the largest temperature
change at the five taps was 0.020 K. The 65-node, 96-cell prediction was
89.0854%, against 86.8256% from the 129-node reduced film and 89.50%
measured. It took 486.4 s with the seed, or 2.23 times the 65-node
reduced solve.

Restoring solute convection at 33 nodes and 96 cells lowered capture
from 89.0830% to 88.9655%. The 0.1175-point change exceeds the
0.01-point limit for neglecting this term. At the same resolution
the lower and upper ionic mobility estimates gave 87.0941% and
89.7957% capture. These cases measure sensitivity to the joint
mobility changes without adjusting rates against column data.

The corrected and earlier column results await independent review. Native liquid equilibrium
used MA57. HSL, a collection of Fortran codes for large-scale
scientific computation. https://www.hsl.rl.ac.uk/
