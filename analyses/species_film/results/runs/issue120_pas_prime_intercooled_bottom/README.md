# Issue 120 · Rich loading and bottom CO₂ fugacity with PAS′

The retained [PAS′ intercooled columns](../issue120_pas_prime_absorber/README.md) carry no rich loading or driving force in their summary. `evaluate.py` reads both from the saved states of K6, K6-corrected, K9 and 3A with the [#114 routines](../../../scripts/issue114_pas_intercooled/summarize.py) and the same Engine wheel. No column is solved. Every attempt passes the #114 acceptance checks on the Fit A feeds and grid, and its capture equals the retained PAS′ summary.

At the common multiplier 0.5902 PAS′ lowers rich loading by 0.0127–0.0144 mol/mol. At the Fit A bottom state it raises the liquid CO₂ fugacity by 2.67–5.26 kPa. In the coupled solution the bottom driving force falls by 0.11–0.42 kPa, so the state of the leaving solvent offsets at least 90 % of that rise. The provisional PAS set kept the driving force within 0.085 kPa of Fit A, and that bound does not carry over to PAS′.

[Rich loading, capture, bottom fugacity and 3A tap RMSE](summary.csv) · [Fugacity at the Fit A and PAS′ bottom states](fixed_state.csv)

Run from the repository root with `uv run --frozen python analyses/species_film/results/runs/issue120_pas_prime_intercooled_bottom/evaluate.py` (about 20 s). The liquid equilibria use MA57 through `EPCSAFT_HSL_LIBRARY`.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
