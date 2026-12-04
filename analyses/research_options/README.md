# Research options

The research command previews a TOML request by default. Add `--run` and
supply a new output directory and a wall limit to execute a calculation.

```bash
uv run --frozen python src/mea_absorption_column/research.py --list-options
uv run --frozen python src/mea_absorption_column/research.py analyses/research_options/options.toml
uv run --frozen python -m mea_absorption_column.research analyses/research_options/options.toml --run
```

Requests with a `[case]` table or paired solvent declarations default to
`twelve_state_conserved`. It uses CasADi/IPOPT, `trapezoidal`, `reactive_epcsaft`,
`equilibrium_manifold`, and `case_declared_native_inputs` by default. Select
`central` or `upwind` through `numerics.method`. Use
`initialization.policy = "linear_absorption"` with a capture fraction and a
temperature bulge in K to specify a separate start. The retained [initialization
study](../bvp_solution_methods/results/runs/issue19_slice_a_starts_srp_lg7/README.md)
includes SRP-LG7.

Use the physical case JSON or `[case.intercooling]` to supply top-first draw
fractions and return temperatures. An override can supply either list alone,
leaving the other list from the case. For requests with a cooler between
adjacent beds, `numerics.nodes` is the mesh size per bed. The [intercooling
study](../bvp_solution_methods/results/runs/issue19_slice_b_intercooled/README.md)
includes cooled reduced and species-film runs.

The example TOML selects the flat `seven_state` benchmark interface for one
nine-species Case 3C calculation. Its `[cases]` table selects case groups,
`[settings]` sets benchmark options, and `[solver_settings]` supplies model and
numerical options. Use `preset = "seven_state_legacy"` with a singular
`[case]` table for the frozen seven-state reference preset.

## Declared Limits

| Selection | Twelve-state conserved | Seven-state legacy |
|---|---|---|
| Case and states | Requires physical-input JSON in canonical SI. Uses physical height and conserved balances. Built-in aqueous MEA uses three liquid and four vapor feeds. Paired thermodynamic and transport declarations identify the case, feed/species mappings, branch policy, quadrature and density. | Uses normalized height, constant pressure and the legacy enthalpy layout. The coupled `van_t_hoff` and `epcsaft` energy options use the temperature layout. The preset does not accept paired solvent declarations. |
| Thermodynamics and properties | `reactive_epcsaft` uses native total enthalpy and hydraulic pressure drop. Density is `solved_state` by default, with `correlation` available. `mathematical_neutral` requires the manufactured declarations, `equilibrium_manifold`, mathematical enthalpy and prescribed closures. `enrtl_zhang2011` and `enrtl_local6` require declared MEA, correlation density, `van_t_hoff` energy and trapezoidal `enhancement_reference` or `species_film`. Broader second-solvent prediction and a built-in MDEA preset are unavailable. | `ideal_henry`, `epcsaft_neutral`, `epcsaft_ionic`, `epcsaft_reactive_nine` and both eNRTL selections. eNRTL requires an unstaged numerical-Jacobian `scipy-bvp`, correlation properties, wet PC-SAFT vapor and unmodified Fit A for the comparison. It can select VLE-derived calorics with temperature states. |
| Film and heat transfer | `equilibrium_manifold` and `finite_rate_film` use harmonic-mean Onsager mobility. `enhancement_reference` requires the original MEA species order and does not use a mobility selection. `finite_rate_film` uses `n2o_analogy` or `epcsaft_free_co2` and alone admits non-unit liquid transport multipliers. Finite liquid heat resistance requires the supported MEA finite-rate or species film. Interface-temperature film properties require species film with finite heat resistance. | The preset uses `enhancement_factor` with explicit or implicit enhancement. The flat benchmark also accepts a frozen `reactive_film_linearization` on unstaged beds. It needs positions spanning normalized [0, 1], conductances and bulk fugacities. |
| Species film | Trapezoidal only, with supported MEA transport, explicit film cells and a frozen rate multiplier. The accepted reduced seed must match case inputs, grid, cooler settings, thermodynamics and Engine identity. Across checkouts, repository-relative dependency paths and all input SHA-256 hashes must match. Use a `finite_rate_film` seed for native MEA or an `enhancement_reference` seed for eNRTL, including the eNRTL wheel identity. Source homotopy, `linear_absorption`, design and a separate mobility law are unavailable on this film. | Unavailable. |
| Discretization and derivatives | Trapezoidal, central and countercurrent upwind. Central needs at least three nodes. Quadrature and film cell counts are at least two. Cosine clustering, when supplied, lies in (0, 1]. Source homotopy requires trapezoidal and both steps with 0 < minimum ≤ initial ≤ 1. It requires the case start and excludes coolers, design and species film. Shooting and reduced collocation are available through the separate caller-supplied formulation. Native actions required by the selected graph must be available. | `single`, `scipy-bvp` and `finite`. The native Jacobian requires unstaged nine-species `scipy-bvp`, a raw or bounded-guarded raw state transform, bidirectional flux, explicit enhancement and temperature states. The preset also requires ePC-SAFT energy for these states. Other supported closures use numerical derivatives. Implicit enhancement failures propagate. |
| Initialization | The case seed must match the feeds and packing void fraction. Built-in inputs use a void fraction of 0.97 and temperature bounds of 293.15–393.15 K. The case or its transport declaration supplies the interface bracket. Built-in inputs admit loading-policy overrides. Declared inputs fix the branch policy. `linear_absorption` requires `capture_fraction` in [0, 1) and a finite `temperature_bulge_k` that keeps the profile inside the bounds. It excludes retained profiles, species film and source homotopy. Reused profiles must match inputs, Engine, scales and bed endpoints and pass the native checks. | Uses `legacy_capture_temperature_guesses` with optional CO₂ and H₂O capture guesses. |
| Intercooling | Trapezoidal with one cooler per bed interface. Specify one draw fraction in [0, 1] and one return temperature strictly inside the case bounds per cooler. Species film requires a reduced seed with the same cooler conditions. Design and source homotopy are unavailable with coolers. | `case.intercooling` is unavailable. Legacy SciPy runs auto-stage when the case has multiple beds or any intercoolers. The resolver refuses staged eNRTL and native Jacobians. A staged pumparound with intercoolers requires temperature states, which the reactive caloric models select by default. Frozen film profiles require unstaged beds. |
| Design | Minimizes one common liquid inlet scale under a CO₂ capture target. Requires an uncooled `equilibrium_manifold` with upwind or trapezoidal differences and no source homotopy. The capture target is strictly between 0 and 1, and increasing positive scale bounds must contain the initial scale. Optional inlet parameters follow liquid and vapor feed order, then the two temperatures and pressure. | Unavailable. |
| Execution and Engine | Serial only. Preparation and solving use the verified worker. Explicit Engine selection requires `process_isolation = true` and an immutable wheel and matching interpreter. Native cache disabling, resume and retry are unavailable. | Serial only. Explicit Engine selection and the legacy `disabled` cache policy require isolation. Resume requires a matching retained attempt, source, inputs and Engine. Retry requires resume and writes a sibling attempt. |
| Acceptance | Uses original-equation checks and exploratory physical diagnostics on the configured grid and film quadrature. Separate `acceptance.boundary_residual_max` and `acceptance.capture_error_max_pct` are unavailable on this preset. | Uses solver termination and original-equation checks. Observed-capture agreement is diagnostic unless a capture criterion is supplied. Physical certification is unavailable. |

Invalid preset combinations fail at configuration resolution. Availability of
the selected wheel, native actions, and scientific checks on case and profile
values is assessed during preparation, initialization, or solving. These
checks keep numerical completion and physical validation distinct.

## Caller-supplied conservative equations

Set `formulation = "conserved"` and `problem_factory = "my_study:build_problem"`.
The builder interprets its own `thermo_model` and `film_model` labels and
returns solver keyword arguments.

- `trapezoidal`, `central` and `upwind` use
  `solve_conservative_collocation`. Central requires `boundary_slots` and
  upwind requires `cell_sources`.
- `shooting` and `collocation` use `solve_reduced_bvp` with a constructed
  `ConservedReduction`.

Select the method at the research entry point. Solver keywords may not
duplicate builder keywords. Python callers can use
`research.run_conserved(problem, method, settings)`. The run retains returned
arrays and diagnostics or the exception in `failure.json`.

## Capability checks and evidence

Run the resolver matrix from the repository root with a fresh output directory.

```bash
uv run --frozen python analyses/research_options/scripts/check_capabilities.py /tmp/mea-capability-matrix
```

The matrix records whether each request resolved, its fingerprint or refusal,
and whether it matched the expected outcome. It checks configuration only.
The [research-options notebook](notebook.qmd) retains the October option
product and its bounded solves, including failures and their causes. For later
numerical evidence, see the linked initialization and intercooling studies
and the [eNRTL film comparison](../enrtl_comparison/results/runs/issue115_species_film/README.md).
