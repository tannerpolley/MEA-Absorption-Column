# Scientific project records

This is a PSE project. Use the installed PSE skills and read this file and
[`CONTEXT.md`](CONTEXT.md) before selecting the evidence-justified PSE route.
Active studies live in `analyses/`. Use Research for an unresolved source and
Diagnose for an unexplained numerical result.

For source discovery, use `pse-zotero wiki-context mea-absorption-column --query "<terms>" --json`; repeat with `--global` if the project view is incomplete. Use `pse-zotero wiki-evidence <KEY>` to inspect exact source passages.

## Established owners

| Content | Authoritative location |
|---|---|
| Current question, boundaries, and terminology | [Scientific context](CONTEXT.md) |
| Working manuscript, formulation, methods, style and PDF build | [Publications](https://github.com/tannerpolley/Publications/tree/main/papers/mea-absorption) (private) |
| Manuscript claim provenance | [SOURCE_MAP.md](https://github.com/tannerpolley/Publications/blob/main/papers/mea-absorption/SOURCE_MAP.md) (private), with exact values in the named analysis files |
| Reusable absorber implementation and inputs | `src/mea_absorption_column/` |
| NCCC comparisons | `analyses/nccc_validation/` |
| Reactive-film study | `analyses/reactive_film_evidence/` |
| Reviewed study evidence and supporting readers | [Analysis authority](../../analyses/authority.json) |
| Analysis notebook index | [index.qmd](../../analyses/index.qmd) |
| MDEA research ledger | [MDEA research journal](mdea-research-journal/README.md) |

The finite-rate [reactive_film_methods.md](reactive_film_methods.md) records
an earlier formulation. The working article compares multiple film closures.
Consequential historical decisions remain in their existing documents and Git
history. The submitted revision and reviewer records live on
`codex/fallback-manuscript`.

The [MDEA promotion record](mdea-research-journal/sections/promotion_log.tex)
governs which results can enter the [companion manuscript](https://github.com/tannerpolley/Publications/tree/main/papers/mea-absorption/mdea-companion) (private).

## Study runs

Write new study outputs to ignored `.pse-runs/<study>/<run>/`. Keep failures
and their diagnostics with the attempt. Use the [analysis README](../../analyses/README.md#store-and-promote-results)
for evidence promotion and archived run recovery.

## Display parity

Run the standalone analysis checks with `bash scripts/check.sh`. Check the
article displays separately using a Publications checkout:

```bash
uv run --frozen python scripts/manuscript_displays.py --check --latex-root ../Publications/papers/mea-absorption
```

Pass the actual project directory in a linked worktree. With no flag, the
exporter uses `MEA_PUBLICATIONS_ROOT`, then the project folder within
`PUBLICATIONS_ROOT`, then the sibling Publications project folder. Omit
`--check` to export. The [analysis index](../../analyses/README.md) lists
the three displays and their retained runs. Render individual notebooks with
Quarto and execution disabled.

For a manuscript or figure update, check the rendered output at its intended
size. Include the changed page or figure in the closeout with the retained
source and observed build and numerical checks. In T3, pass a ready-to-embed
PNG or a self-contained HTML preview through the visual-summary workflow.
