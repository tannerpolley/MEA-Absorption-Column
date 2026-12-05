# Analysis notebooks

Start at [the notebook index](index.qmd). Open an individual Quarto source or
render it with execution disabled.

```bash
quarto render analyses/bvp_solution_methods/notebook.qmd --no-execute --to html
```

The column defaults to `twelve_state_conserved` with trapezoidal
CasADi/IPOPT. The working manuscript uses retained one-bed and intercooled
NCCC evidence, including K6, K9 and 3A. The [source map](https://github.com/tannerpolley/Publications/blob/main/MEA-Absorption-Column/SOURCE_MAP.md) (private)
identifies the run behind each manuscript claim. Run `bash scripts/check.sh`
from the repository root to validate the current checkout.

The [display exporter](../scripts/manuscript_displays.py) regenerates these
article files from retained results:

| Article display | Retained run |
|---|---|
| `figures/species-film-capture-temperature.pdf` | [Seven-case species-film comparison](species_film/results/runs/seven_case/README.md) |
| `figures/twelve-state-capture-temperatures.pdf` | [Twelve-state absorber studies](nccc_validation/results/runs/issue109_twelve_state/README.md) |
| `tables/twelve_state_capture.tex` | [Twelve-state absorber studies](nccc_validation/results/runs/issue109_twelve_state/README.md) |

| Analysis | Purpose |
|---|---|
| research_options | Configuration preview, method selection and research index |
| nccc_validation | Retained column/campaign evidence, including submitted results |
| transport_sensitivity | Retained transport perturbations and interpretation |
| reactive_film_evidence | Film formulation, source evidence and campaign comparisons |
| bvp_derivative_trials | BVP verification and supported-negative CasADi comparison |
| bvp_solution_methods | Preserved coupled-method checks; original twelve-state builder remains at its source checkpoint |
| issue16_reactive_film_runtime | Single-state numerical-reachability evidence with unresolved physical inputs |
| greenfield_node_qualification | Engine #148 node checks of the twelve-state Engine quantities (numerical only) |
| physical_acceptance_149 | Engine #149 physical criteria (C3, C5, C6, capture, temperature taps, density) on the adopted record |

Keep each study's inputs, scripts, results and `notebook.qmd` together. Rendering
must not execute model code. Store new attempts in new output directories and
retain failures. The existence of a notebook or converged solve does not establish
an accepted scientific claim. No research configuration is restricted to the
submitted manuscript's chosen case.


## Store and promote results

Write each new attempt to `results/runs/<label>/`. Keep the complete attempt,
including failures, in the run directory. Git admits run READMEs, `summary.csv`
and CSV tables under `tables/` so reviewed evidence can be staged by explicit
path. Other files in new runs, including raw profiles, JSON, logs and caches,
are ignored. Review the staged list when promoting a result. Existing tracked
records retain their original paths and provenance. Add an ignored input or
result file explicitly only when a durable claim needs that exact file, and record
its role and source in the run README.
