# MDEA research companion

This directory separates exploratory MDEA work from the submission-safe MEA manuscript.

- `manuscript/` is the revised MEA fugacity-closure manuscript. It began on 2026-08-25 as an
  exact copy of the frozen MEA manuscript at tag `nce-mea-only-pre-mdea-2026-08-25` and no
  longer matches it. The #97 revision (merge `3c5e4ad3`, then a housekeeping pass) rebuilt it
  around the matched nine-case Henry-law and ePC-SAFT comparison. It contains no MDEA material
  and remains the candidate that may later receive promoted MDEA results. `provenance.json`
  lists the source tag, each revision and the current manuscript tree.
- `research-journal/` records questions, required inputs, source admission, methods, and
  candidate results. It starts with no admitted MDEA result.

MDEA material may move from the journal into the candidate manuscript only after every gate
in `research-journal/sections/promotion_log.tex` is satisfied. The tagged MEA manuscript is
never edited for MDEA exploration.

Build the candidate with:

```bash
bash docs/scientific/latex/mdea-companion/manuscript/scripts/build_main.sh
```

The manuscript's temperature overlays (Case 3C and the 1C to 6C sheet) are the retained images in
`analyses/nccc_validation/results/final/figures/nccc_2017_epcsaft_temperature_overlays/`, which
`sync-figures` copies. Their legends read "NCCC packing taps" because Morgan's Table C2 does not
state the measured phase. Only the legend text was changed; the curves and points are the
original ones. Do not regenerate them with
`render_c_case_campaign_temperature_gallery.py` from its default run folder: that git-ignored
folder now holds a later run (Case 3C capture 85.42 %, not the reported 88.32 %).

Build the research journal with:

```bash
cd docs/scientific/latex/mdea-companion/research-journal
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=builds main.tex
```

Pass `--mirror-root` to the Python Overleaf sync and audit commands, or
`-MirrorRoot` to the PowerShell scripts, to select the mirror checkout.
