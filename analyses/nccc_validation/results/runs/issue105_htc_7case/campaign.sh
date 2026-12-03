#!/usr/bin/env bash
# Run from the repository root. A paired worker group always finishes before
# its endpoints become initial guesses for the next group.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=$(dirname "$0")
run() { uv run --frozen python "$d/solve.py" --workers 2 "$@"; }
uv run --frozen python "$d/inputs.py"
run 7C,33,reduced,ambient 7C,65,reduced,ambient
run 7C,33,reduced,finite 7C,65,reduced,finite 7C,33,species,ambient
run 7C,33,species,finite 7C,65,species,ambient
run 7C,65,species,finite 6C,65,reduced,finite
run 7C,65,species,area_half 7C,65,species,film_ti 6C,65,species,finite
for arm in area_0625 area_075 area_0875 cool_continued; do
    run "7C,65,species,$arm"
done
run 1C,33,reduced,finite 2C,33,reduced,finite 3C,33,reduced,finite 4C,33,reduced,finite 5C,33,reduced,finite
run 1C,33,species,finite 2C,33,species,finite 3C,33,species,finite 4C,33,species,finite 5C,33,species,finite
run 1C,33,species,baseline 2C,33,species,baseline 3C,33,species,baseline 4C,33,species,baseline 5C,33,species,baseline 6C,65,species,baseline 7C,65,species,baseline
run 7C,33,reduced,cool 7C,33,reduced,hl_half 7C,33,reduced,hl_double 7C,33,reduced,wall 7C,33,reduced,hg_half 7C,33,reduced,area_half 7C,33,reduced,absorption
uv run --frozen python "$d/report.py"
