# Analysis notebooks

Start at [the notebook index](index.qmd). Open an individual Quarto source or
render it with execution disabled.

```bash
quarto render analyses/bvp_solution_methods/notebook.qmd --no-execute --to html
```

The column defaults to `twelve_state_conserved` with trapezoidal
CasADi/IPOPT. The working manuscript uses retained one-bed and intercooled
NCCC evidence, including K6, K9 and 3A. The [source map](https://github.com/tannerpolley/Publications/blob/main/papers/mea-absorption/SOURCE_MAP.md) (private)
identifies the run behind each manuscript claim. Run `bash scripts/check.sh`
from the repository root to validate the current checkout.

The [display exporter](../scripts/manuscript_displays.py) regenerates these
article files from retained results:

| Article display | Retained run |
|---|---|
| `figures/species-film-capture-temperature.pdf` | [Seven-case species-film comparison](species_film/results/runs/seven_case/README.md) |
| `figures/twelve-state-capture-temperatures.pdf` | [Twelve-state absorber studies](nccc_validation/results/runs/issue109_twelve_state/README.md) |
| `tables/twelve_state_capture.tex` | [Twelve-state absorber studies](nccc_validation/results/runs/issue109_twelve_state/README.md) |

| Study | Purpose |
|---|---|
| [absorber_optimization](absorber_optimization/notebook.qmd) | Capture-constrained optima and sensitivity of the absorber design |
| [bvp_derivative_trials](bvp_derivative_trials/README.md) | BVP verification and the retained CasADi comparison with typed failures |
| [bvp_solution_methods](bvp_solution_methods/README.md) | Coupled solver, adapter, initialization, and refinement checks |
| [economic_optimization](economic_optimization/results/runs/paper2_b31b_cost_opt/README.md) | Thermal and economic optimization of a commercial B31B capture island |
| [engine_wheel_adoption](engine_wheel_adoption/notebook.qmd) | Engine wheel integration and column conservation evidence |
| [enrtl_comparison](enrtl_comparison/results/runs/issue118_enrtl_dugas_recalibration/README.md) | eNRTL film, liquid calorics, and independent Dugas calibration comparisons |
| [greenfield_node_qualification](greenfield_node_qualification/README.md) | Engine #148 numerical checks of twelve-state node quantities |
| [issue16_reactive_film_runtime](issue16_reactive_film_runtime/notebook.qmd) | Single-state numerical reachability with provisional physical inputs |
| [legacy_srp_lhc_probe](legacy_srp_lhc_probe/README.md) | Legacy SRP-LHC solver and water treatment diagnostics |
| [liquid_density](liquid_density/notebook.qmd) | Fit-A solution density and its effect on absorption predictions |
| [mdea_shahid_r2](mdea_shahid_r2/results/runs/issue102_part_b_species_film/README.md) | Shahid R2 thermal-pinch and finite-rate MDEA film comparisons |
| [nccc_validation](nccc_validation/README.md) | Retained one-bed and wider NCCC column comparisons and film-input admission evidence |
| [physical_acceptance_149](physical_acceptance_149/README.md) | Engine #149 physical criteria on the adopted record, including limits in heat capacity and density |
| [reactive_film_evidence](reactive_film_evidence/README.md) | Film formulation, source evidence, and campaign comparisons |
| [research_options](research_options/notebook.qmd) | Configuration preview, method selection, and research index |
| [rigorous_film_inputs](rigorous_film_inputs/README.md) | Reaction and transport inputs, measurement anchors, and unresolved input requirements |
| [solver_cost](solver_cost/README.md) | Solver cost, mesh refinement, and wheel replay comparisons |
| [species_film](species_film/README.md) | Species-resolved film methods and NCCC capture and temperature comparisons |
| [stripper_flowsheet](stripper_flowsheet/results/runs/issue120_closed_loop/README.md) | Closed-loop absorber–stripper comparison within 393.15 K |
| [stripper_scoping](stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl/README.md) | Reboiler-duty scoping across MEA property models |
| [transport_sensitivity](transport_sensitivity/README.md) | Retained transport perturbations and interpretation |
| [water_volatility](water_volatility/results/runs/fit_a/README.md) | Fit-A Case 7C water transfer and measured comparisons |

## Store and promote results

Write each new attempt to ignored `.pse-runs/<study>/<run>/`. Retain a compact
case table that includes status, residuals, partial values, and the cause of
any refusal. Keep the complete attempts and unique diagnostics in scratch.
Before clearing never-integrated scratch, verify a retrievable locator and
hash in the approved external artifact store. Render notebooks with execution
disabled.

[The checked authority inventory](authority.json) owns the exact paths of
reviewed current evidence, its defining inputs, and supporting artifacts with
named readers. Review the case basis and evidence before refreshing a current
fingerprint. The local checks inspect the commit and index. Hosted checks
inspect the proposed merge or main commit.

Existing run roots and NCCC's superseded final tree are frozen during
enrollment. Before retiring an integrated copy, verify recovery from the remote
`archive/<study>/issue127-pre-cleanup` tag. The
[archive policy and recovery list](https://github.com/tannerpolley/MEA-Absorption-Column/issues/127#issuecomment-7540539494)
also identify the two NCCC bundle-1 snapshots. Historical Publications pins
continue to resolve in Git.

### Exact files above the default size limits

- The seven-case species display reads the original axial profile CSV, which
  includes the native-node traces at each reported axial resolution. Sampling
  the file would change its coverage and provenance.
- The twelve-state replay reads six complete #109 and #103 attempts for the
  native grid and liquid temperatures and verifies their selected paths
  against the reviewed summary. The #109 response record and #117 provenance
  preserve the recorded response and per-attempt identities.
- The BVP manifests and README refer to the full typed CasADi probe,
  analytic CSE check, and source-homotopy attempt records. Their diagnostic
  and failure details are retained at their recorded precision.
- The reactive-column sensitivity reader retains complete parameter snapshots
  and their provenance so the perturbed fields can be traced to the exact
  source documents and compared with the reference.
