#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg

mkdir -p .tmp_local
scratch=$(mktemp -d .tmp_local/check.XXXXXX)
check_study() {
  local script=$1
  shift
  local log="$scratch/${script//\//_}.log"
  if timeout 300 uv run --frozen python "analyses/$script" "$@" >"$log" 2>&1; then
    printf 'Passed %s\n' "$script"
  else
    cat "$log" >&2
    printf 'Failed %s. Evidence is in %s\n' "$script" "$scratch" >&2
    return 1
  fi
}

printf 'Source syntax and documentation links\n'
bash -n scripts/check.sh
bash -n scripts/setup_environment.sh
bash -n .githooks/pre-push
uv run --frozen python scripts/check_repository_sources.py
if uv run --frozen sh -c 'command -v ruff' >/dev/null 2>&1; then
  # Fatal rules only. Historical study scripts use several formatting styles.
  uv run --frozen ruff check --select E9,F63,F7,F82 src tests scripts analyses --exclude results
fi

printf 'Pinned Engine integration\n'
uv run --frozen python scripts/check_epcsaft_integration.py

printf 'Retained study and figure checks\n'
check_study research_options/scripts/check_capabilities.py "$scratch/capabilities"
check_study bvp_solution_methods/scripts/check_adapters.py --output "$scratch/adapters"
check_study bvp_solution_methods/scripts/check_native_adapter.py --output "$scratch/native.json"
check_study nccc_validation/scripts/validate_results.py --checkout-only
check_study nccc_validation/scripts/check_epcsaft_properties.py "$scratch/epcsaft"
check_study reactive_film_evidence/scripts/check_closure_limits.py --output "$scratch/closure.json"
check_study species_film/scripts/check_film.py "$scratch/species" analytic
check_study reactive_film_evidence/scripts/check_finite_rate_film.py "$scratch/finite-rate"
mkdir "$scratch/equilibrium"
check_study species_film/scripts/check_equilibrium.py "$scratch/equilibrium"
check_study engine_wheel_adoption/scripts/check_conservation.py --output "$scratch/conservation.json"
check_study research_options/scripts/check_seven_state_balances.py \
  analyses/research_options/results/runs/engine_ionic_3c_verified_20261029 --output "$scratch/seven-state.json"
check_study transport_sensitivity/figures/response/scripts/check_derivatives.py \
  --model-root . --output "$scratch/derivatives.json"
check_study nccc_validation/figures/reactive_parallel/scripts/render.py --render-only --output "$scratch/parallel"
check_study nccc_validation/figures/twelve_state/scripts/render.py --output "$scratch/one-bed"
intercooled=species_film/results/runs/issue114_pas_intercooled
mkdir "$scratch/intercooled"
cp "analyses/$intercooled"/{summary,driving_force,3A_taps}.csv "$scratch/intercooled"
check_study "$intercooled/plot.py" --output "$scratch/intercooled"

printf 'Manuscript freshness\n'
latex=docs/scientific/latex
uv run --frozen python "$latex/scripts/latex_workflows.py" sync-bibliography --check
if [[ -f "$latex/builds/main.pdf" ]]; then
  uv run --frozen python "$latex/scripts/check_main_pdf_fresh.py"
else
  printf 'PDF freshness applies after a manuscript build. Source links and bibliography passed.\n'
fi

printf 'Unit tests and retained comparison/figure pipeline\n'
uv run --frozen pytest tests analyses/bvp_solution_methods/tests
printf 'Study check evidence is in %s\n' "$scratch"
