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
