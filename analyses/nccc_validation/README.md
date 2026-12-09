# NCCC Validation Analysis

The [analysis inventory](../authority.json) identifies reviewed comparison evidence
and exact replay inputs. Write new runs under `.pse-runs/nccc_validation/`.

## Column comparisons

- [Twelve-state one-bed comparison](results/runs/issue109_twelve_state/README.md)
- [Wider NCCC comparison](results/runs/issue117_wider_nccc/README.md)
- [Common-basis comparison](results/runs/issue107_common_basis/README.md)
- [Liquid heat resistance](results/runs/issue105_htc_7case/README.md)
- [Fit-A Case 5C absorption enthalpy](results/runs/fitA_epcsaft_properties_20261128/C5_absorption_enthalpy.csv)
- [Measured one-bed case lookup](results/reference/nccc_one_bed_case_scope.csv)
  and its [original locator](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/final-046519dc/analyses/nccc_validation/results/final/tables/nccc_one_bed_case_scope.csv)

The [twelve-state renderer](scripts/twelve_state/render.py) reads the
reviewed summaries and exact plotted attempts from the analysis inventory. The
[retained figure](figures/twelve_state/output/twelve-state-capture-temperatures.pdf)
and its [source rows](figures/twelve_state/output/twelve-state-capture-temperatures.csv)
record the displayed curves. The [reactive-parallel renderer](scripts/reactive_parallel/render.py)
uses `--render-only` to read its compact figure tables.

`scripts/run_reactive_column.py` runs the nine-species model on the reported
dry-gas mass and saturated inlet basis. Its default fit-A case uses Engine
density and caloric properties in both phases, Engine water fugacities for
transfer, and Engine water saturation at the inlet. Use `correlation` with
`--liquid-density-source`, `--energy-model`, `--water-transfer-source` or
`--inlet-humidity-source` to reproduce each earlier closure. The density
selector controls both phases. The older `seven_state_legacy` preset preserves
its original enthalpy state layout and property choices.

The [archived #99 campaign](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/fitA_epcsaft_properties_20261128)
holds its solver commands, wall limits, logs, Engine identity, and raw profiles.
HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Bundle 3 source and release receipts

The [comparison](results/runs/issue78_bundle3/comparison.json),
[transport records](results/runs/issue78_bundle3/transport/transport_inputs.csv)
and [corrected release summary](results/runs/issue78_bundle3_correction/release/summary.json)
record the verified parameter archive identity and source reconstruction. The
release declared five states, blocked all five and created no release files.
The correction excludes all 68 loaded density and 75 loaded viscosity rows
because the reported uncertainty estimates cannot be assigned to individual
loaded rows. The 35 unloaded rows for each property remain admitted as
observations. See the [supersession note](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/final-046519dc/analyses/nccc_validation/results/final/SUPERSEDED.md)
and Amine-Thermodynamics [#152](https://github.com/tannerpolley/Amine-Thermodynamics/issues/152)
and [#194](https://github.com/tannerpolley/Amine-Thermodynamics/issues/194).
The subsequent #83 selection of a hydraulic density source has its own evidence
in the [Fit-A density study](../liquid_density/results/runs/fit_a/density_summary.json).

```bash
uv run --frozen python analyses/nccc_validation/scripts/check_issue78_bundle3.py --check-retained
```

Replay the full source and release gates from a checkout of
[`archive/nccc_validation/issue127-pre-cleanup`](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation).
Use the upstream source documents and Amine-Thermodynamics owner revisions
recorded in the input JSON, and create the ignored output explicitly.

```bash
uv run --frozen python analyses/nccc_validation/scripts/check_issue78_bundle3.py --stage transport --output-dir .pse-runs/nccc_validation/issue78_bundle3
uv run --frozen python analyses/nccc_validation/scripts/check_issue78_bundle3.py --stage release --output-dir .pse-runs/nccc_validation/issue78_bundle3
```

## Historical evidence

The [archived notebook and assets](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/notebook.qmd)
include the complete galleries, preliminary and failed attempts, and commands
for the earlier comparisons. The [historical validator and final tree](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/nccc_validation/final-046519dc/analyses/nccc_validation)
and the [original bundle-1 inputs](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/nccc_validation/bundle1-inputs-pre-repin/analyses/nccc_validation)
preserve the archived checks. For a historical result, use its recorded
`source_revision` to recover the exact generating source and inputs.
