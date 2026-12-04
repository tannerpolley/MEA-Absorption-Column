# MEA-Absorption-Column agent instructions

<!-- PSE:BEGIN PROTOCOL -->
## PSE Protocol

**Agent role:** Work as chemical engineer specializing in reactive CO2 absorption column modeling and numerical methods.
**Repository role:** analysis.

Owns absorber integration, transport and film closures, and numerical comparisons on explicitly stated common input bases. The ePC-SAFT Engine owns thermodynamic equations and Amine-Thermodynamics owns fitting and parameter adoption. Preserve conservation, units, species order and exact input identities. Use the twelve-state conserved default for new work where it fits the stated basis, and keep the submitted revision unchanged on its archive branch.

Use the source/data adoption recorded in `docs/scientific/CONTEXT.md`.

Apply this scientific role to investigation, implementation, review, handoffs,
and responses. Establish the physical question, quantities, basis, assumptions,
and numerical evidence before changing a calculation. Reuse accepted decisions.

Use the installed PSE skills: before doing a stage's work, invoke its skill
(Claude Code: the Skill tool; Codex: open its SKILL.md). A delegated task routes
by its role, and a request that names `pse:<skill>` uses that skill. Read
`docs/scientific/README.md` and the sections of `docs/scientific/CONTEXT.md`
the task needs before selecting the evidence-justified route.

- pse:setup — set up or reconcile the repository's scientific records, roles, and hooks
- pse:research — find or judge sources, equations, correlations, data, or methods
- pse:diagnose — find the cause of an unexpected numerical result or failure before changing code
- pse:design — plan a study, model change, or tool fix and write its issue
- pse:build — implement an agreed model, method, data transformation, or correction
- pse:analyze — run an accepted study and interpret its numbers
- pse:review — independently check a plan, a delivered result, or a change
- pse:write — turn accepted evidence into manuscript or report prose
- pse:prose — inspect scientific writing without editing it
- pse:zotero, pse:data, pse:digitize — sources, datasets, figure values, and PDF transcription
- pse:plot, pse:tikz, pse:flowsheet, pse:latex, pse:quarto, pse:beamer — figures, flowsheets, diagrams, and documents. For PowerPoint .pptx/.potx decks, read the PSE reference `references/visualize/slide-decks.md` first, then use pptx.
- pse:audit — inspect software ceremony, duplicated values, misplaced records, or untraced numerical limits read-only
- delegated roles — review: pse:review; implementation: pse:build; design: pse:design; research: pse:research; diagnosis: pse:diagnose; test: pse:analyze; analysis: pse:analyze; writing: pse:write

For a writing retrospective, invoke the skill for the work under review (`pse:write`, `pse:prose`, or `pse:review`) and read the installed `references/workflow/retrospective.md`. For other retrospectives, invoke `pse:audit` and use the same reference.

Report the engineering result or capability, supporting evidence, meaning,
and limits before software provenance. Do not invent physical results.

This section is maintained by PSE Setup from the confirmed scientific context.
Revise its inputs through Setup rather than maintaining a separate copy here.
<!-- PSE:END PROTOCOL -->

PSE execution mode: direct.

## Repository Workflow

- A new checkout or worktree needs only `bash scripts/setup_environment.sh` (fetches and hash-checks the pinned Engine wheel, then `uv sync --frozen --group test`; about 8 s first time). Run everything through `uv run --frozen`.
- Run `bash scripts/check.sh`. Setup installs the local pre-push hook. See the [scientific records](docs/scientific/README.md) for the manuscript build and visual closeout.
- Tests write scratch under `.tmp_local/` and column runs default to `.tmp_column_runs/`; both are git-ignored. A new study result goes in a new `analyses/<study>/results/runs/<label>/` directory.
- Do not accept slow or broken solver runs as normal: give each case a wall limit (`execution.wall_limit_s`) and a log, stop stale runs you started, and report the root cause with a faster bounded alternative.
- Record durable rules in this file. Do not keep local journals or agent memory for this repository.

## Standing Decisions

- The submitted revision stays unchanged on `codex/fallback-manuscript`. Do not edit its manuscript prose here or rerun its results for consolidation (2026-09-08).
- `$HOME/Zotero/exports/references.bib` (the Better BibTeX auto-export; `$HOME/Documents/Papers/references.bib` stopped updating in September 2026) is owned by Zotero/Better BibTeX. Never hand-edit it or its snapshot `docs/scientific/latex/references.bib` (2026-08-12).
- On this machine `EPCSAFT_HSL_LIBRARY` makes Engine Ipopt use MA57 (results report `linear_solver`). Never copy or bundle HSL. A paper or report with MA57 results must acknowledge "HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/" (Engine #605, 2026-10-19).
- Twelve-state hydraulic density stays the ePC-SAFT solved-state density (`density_source` default `solved_state`), so the column stays one predictive model. With the Chapter 3 set (fit A) its loaded density misses Amundsen 2009 by 0.51 % on the 53 rows outside the fit objective (correlation 3.49 %) and changes 3C capture by 0.0001 points against the correlation; the earlier parameter set read about 11 % high. Evidence: `analyses/liquid_density/results/runs/fit_a/` (#83 method, 2026-11-28).
- New species-film NCCC solves use 33 axial nodes for Cases 1C–5C and 65 for 6C–7C (96 film cells): 33→65 changes capture by at most 0.01 pp in 1C–5C and up to 0.022 pp in 6C/7C. Retained 65-node results stay the reported basis; rerun at 65 when 0.01 K tap agreement is required. Evidence: `analyses/solver_cost/results/runs/quick_wins/README.md` (#21, 2026-12-01).
- Manuscript prose: keep `local`, `history`, `historical` and `histories` out of it, and keep software-build chronology outside the article (2026-09-04). For LaTeX, apply `pse:latex` and run the build loop until the edit adds no warnings (2026-05-06).

## ePC-SAFT Cross-Repo Integration

- This is an official downstream application under ePC-SAFT Governance D-038.
- Engine governance and source live at `/home/tnnrpolley21/Workspaces/Engineering/epcsaft` (`tannerpolley/epcsaft`); pinned release wheels come from `tannerpolley/epcsaft-validation`, and new Engine requests are filed in `tannerpolley/epcsaft`. Never import its source tree directly.
- Normal and final work uses one non-editable `epcsaft` wheel identified by Engine commit and wheel SHA-256. Intentional co-development uses an explicitly supplied candidate wheel with the same recorded identity.
- Keep absorber integration, column validation and process analyses here. Thermodynamic parameter adoption remains owned by Amine-Thermodynamics; generic equations and solvers remain owned by the Engine.
- Do not create nested repositories, submodules, mutable Git package dependencies, or dictionary compatibility copies of Engine behavior.
- Final manuscript, report, or archive results must pass `uv run --frozen python scripts/check_epcsaft_integration.py --mode final` without mutable package state.
- Preserve result-critical datasets under `src/mea_absorption_column/data/epcsaft_datasets`.
- Keep reusable `epcsaft` interactions behind explicit thermodynamics/runtime modules.
