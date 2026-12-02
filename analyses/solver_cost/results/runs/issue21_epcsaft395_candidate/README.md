# Engine pressure-action batches in Case 3C

This [issue #21](https://github.com/tannerpolley/MEA-Absorption-Column/issues/21) comparison uses the twelve-state Case 3C absorber on Fit A, 33 cosine-clustered trapezoidal axial nodes, 96 film cells, and a film rate multiplier of 0.5902. [Engine #395](https://github.com/tannerpolley/epcsaft/issues/395) returns one independent first-action result per supplied direction in input order. The column passes the liquid branch and its cached pressure-closed anchor into one native request per film Jacobian block. The original column assembly consumes each result and still attributes a refusal to its original input coordinate and film point.

## Basis and timing

The candidate is the non-editable cp313 wheel built from a detached checkout of Engine `38fba6d496b64f932c3235359f86fc4ffa7393cf`, which contains `b04974d0`. Its SHA-256 is `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. The checkout was made under ignored scratch from the local Engine repository. The build used Engine's standard `tools/setup.sh --wheel` and auditwheel repair. [Wheel identity](wheel.json) · [Candidate verification](verification_candidate.txt).

Both species solves used the same accepted reduced-film seed generated with the candidate wheel. The column verifies the seed's Engine identity. The scalar benchmark temporarily removed `Mixture.pressure_first_actions` in its worker to exercise the production fallback. The two solves ran sequentially on the shared Ryzen 9 5900XT host with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` set to 1. Each worker had a 220 s wall limit and its own retained solver output. Timings include configuration, initialization, IPOPT, certification, and attempt writing. Peak one-minute load was sampled about every two seconds. [Timing data](timing.csv).

| Engine and route | Wall (s) | CPU (s) | IPOPT iterations | Launch load | Peak load |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate reduced seed | 79.7 | 79.3 | 10 | 5.16 | 5.81 |
| Candidate scalar | 123.6 | 123.3 | 6 | 4.75 | 4.75 |
| Candidate batched | 86.3 | 86.2 | 6 | 4.38 | 4.66 |
| Pinned scalar, median of three retained species runs | 106.1 | 105.5 | 5 | 7.67–<8.00 | 7.67–12.23 |

Batching cut wall time by 30.2% and CPU time by 30.1%, or 1.43× on both measures. The recorded CasADi Jacobian time fell from 105.0 to 67.5 s. The reduced seed was prepared once and its cost sits outside the paired species timings. All candidate launches and sampled peaks were below 8.

The [retained pinned comparison](../callback_batches/README.md) used Engine `10b6a052`. The batched candidate was 18.7% faster in wall time and 18.2% faster in CPU time than those medians. The pinned runs used their own verified reduced seed and ran under different host load. At IPOPT iteration five, the candidate's primal violation was `1.29e-7`, above the configured `1e-7` constraint tolerance. The pinned result was at `2.21e-8`; both candidate runs reached acceptance at iteration six.

Outer IPOPT used MUMPS 5.4.1 and the candidate species runs reported MA57 for liquid equilibrium. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Numerical parity and conservation

The candidate pair captured **88.488691% CO₂**. Its capture and both phases' temperatures at the retained tap positions differed by **0.0 pp** and **0.0 K**, within the 0.0001 pp and 0.01 K limits. The initial iterate, scaled residual, residual returned with the Jacobian, sparse Jacobian structure and entries, and the full 1,075-by-33 solved state matrix matched bit for bit. The two trials refer to the same compressed numerical record. [Scalar probe](scalar/residual_jacobian.json) · [Batched probe](batched/residual_jacobian.json) · [Parity table](parity.csv).

Both trials passed column and film conservation. The maximum scaled column residual was `5.2e-8` against `1e-7`, the maximum scaled film defect was `3.5e-8` against `1e-6`, and scaled bound violation was zero. The [scalar](scalar/3C-33-1-species-1.json) and [batched](batched/3C-33-1-species-1.json) attempt records link to the state and certificates.

Compared with the retained pinned run, the capture and tap temperature differences were each below `1e-8` in their reporting units. The maximum solved-state difference divided by the solver's per-state scales was below `1e-9`. The pinned Jacobian and residual fingerprints are from its own initial iterate. Bitwise residual and Jacobian parity applies to the paired candidate runs at their shared iterate.

## Verification and reproduction

The candidate wheel passed all 10 focused tests and the integration check in the `dev` lane for immutable research wheels. After `bash scripts/setup_environment.sh` restored the pinned wheel, eight focused tests passed and two tests requiring the native candidate API skipped. The final Engine integration check passed against the pinned SHA-256. The tests exercise one request per film point, chart ordering and dependent coordinates, sparse blocks, and native and injected refusals. [Candidate checks](verification_candidate.txt) · [Pinned checks](verification_pinned.txt).

The first [launcher request](seed/launcher-preflight.json) stopped at configuration validation. Setting `execution.process_isolation=true` enabled the explicit wheel selection and the accepted runs followed. [Campaign log](campaign.log).

Run from the column repository root with a fresh result label and the candidate wheel at its recorded path or with the path updated below.

```bash
bash scripts/setup_environment.sh
wheel="$(realpath .tmp_local/issue21_epcsaft395/wheel/*.whl)"
uv pip install --python .venv/bin/python --reinstall-package epcsaft --no-deps "$wheel"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --frozen --no-sync pytest tests/test_thermodynamic_callback_batches.py
uv run --frozen --no-sync python scripts/check_epcsaft_integration.py --mode dev
timeout 900s uv run --frozen --no-sync python analyses/solver_cost/scripts/pressure_first_actions.py \
  analyses/solver_cost/results/runs/issue21_epcsaft395_replay \
  --wheel "$wheel" --commit 38fba6d496b64f932c3235359f86fc4ffa7393cf
bash scripts/setup_environment.sh
uv run --frozen pytest tests/test_thermodynamic_callback_batches.py
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
```
