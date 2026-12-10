# Commercial MEA capture-island design and cost for B31B

At 90% CO₂ capture, the best stationary designs found with the reference film closure cost **47.92 USD/t for P0 and 47.20 USD/t for PAS′**. PAS′ reduces specific reboiler duty by 0.05659 GJ/t and modeled cost by 0.72 USD/t. The comparison survives mesh refinement. The hardware transfer is asymmetric, and both fixed-design alternate-film cases miss the hydraulic acceptance target. The study follows [Issue #121](https://github.com/tannerpolley/MEA-Absorption-Column/issues/121) and [Revisions 1](https://github.com/tannerpolley/MEA-Absorption-Column/issues/121#issuecomment-7532562701), [1.1](https://github.com/tannerpolley/MEA-Absorption-Column/issues/121#issuecomment-7532721674), and [1.2](https://github.com/tannerpolley/MEA-Absorption-Column/issues/121#issuecomment-7535231966).

## Model and numerical basis

The matched NETL Rev. 4 Case B31B NGCC feed supplies four trains of 9,279.1 mol/s each at 4.226 mol% CO₂. Both thermodynamic bundles use 30 wt% unloaded MEA and the same transport and costing inputs. The plant captures 1.6654 Mt CO₂/yr at a capacity factor of 0.85. The primary inside-battery-limits (ISBL) boundary starts at the post-DCC blower suction at 313.15 K and 105 kPa and ends at the partial-condenser vapor product at 313.15 K and the solved stripper top pressure. The island includes the packed beds, cross-exchanger, kettle, condenser and reflux equipment, trim cooler, train auxiliaries and allocated shared services. It uses zero wash height ($H_w=0$ m). Pretreatment, wash, the NGCC host and compression/drying are outside the primary boundary.

The costs are in 2018 USD, with catalog costs converted from 2021 USD by CEPCI 603.1/708.0. The QGESS capital ladder takes bare erected cost (BEC) through total plant cost (TPC), total overnight cost (TOC) and total as-spent cost (TASC), then applies the fixed charge factor (FCF) to TASC to give annualized capital. TASC is 1.093 times TOC. The primary ledger uses capture account 5.1, including the five-hour initial MEA fill once in TPC, and applies the capacity factor once to variable operating costs. Fixed O&M includes labor, administration and property tax/insurance. Maintenance materials are variable O&M. Standalone tariffs are 6 USD/GJ for LP steam and 60 USD/MWh for electricity. Cooling-water purchases apply the exact QGESS raw-water tariff of 0.00190 USD/US gal to the 2.1343% withdrawal share of circulation, plus treatment chemicals. Tower fan and pump power are in electricity. MEA purchases use 1.5 kg/t CO₂ at 2.09 USD/kg (3.135 USD/t directly), with inventory and the solvent equipment sizing proxy carried in the capital ledger. The base FCF is 0.0707.

This is an **AACE Class 4 conceptual estimate** aligned with AACE RP 18R-97, without certified cost-engineering endorsement. Hydraulics and transport use Sulzer MellapakPlus 252Y parameters. Capital accounts 3.3 and 11.3 use the **B&V packing-volume proxy**, with no vendor quotation for that packing. The frozen, same-input IDAES B31B replay with DCC/wash and 6 m wash height matches 170 outputs with a maximum scaled discrepancy of 1.56 × 10⁻¹³, against a 10⁻⁴ gate. The replay covers equipment, capture and host aggregates, owner costs and operating resources. It verifies accounting on matched sizing inputs. The commercial optimization uses the standalone boundary above. [Pinned replay fixture](../../../../../tests/fixtures/idaes_b31b_cost_replay.json)

The simultaneous CasADi/IPOPT model uses the twelve-state conserved beds from Issue #120. The commercial stripper is nonisobaric. The rich-side pump holds the cross-exchanger at least 50 kPa above the rich-outlet bubble pressure and covers lift and line losses. The runner formulates separate smooth isenthalpic letdown problems for the subcooled liquid and flashing branches at the stripper top pressure. Flash liquid enters the reflux mixer and flash vapor joins the stripper overhead before the partial condenser. The commercial caloric floor is 298.15 K. The absorber top is fixed at 105 kPa and the absorber bottom has a 105 kPa lower bound, which keeps blower head positive during trial evaluations. The [flash conditioning fix](https://github.com/tannerpolley/MEA-Absorption-Column/commit/33d2e807eb457d416c5f655f316ecee5679edbf4) removes duplicate variable bounds on equality-pinned flash variables to restore the linear independence constraint qualification (LICQ) for those rows. Some retained attempts predate that fix. The attempt provenance identifies the solver source for each case.

Both bundles admitted the common absorber and stripper packed height × diameter of **20 × 14 m and 12 × 6.5 m** at the preflight controls (0.22 mol/mol, 150 kPa, 10 K). The earlier 12.25 m absorber and 4 m stripper diameters gave peak flooding fractions of 0.955 and 1.963 for P0 and 0.955 and 1.686 for PAS′ with the caps relaxed. At the admitted dimensions, the corresponding peaks were 0.734 and 0.609 for P0 and 0.735 and 0.565 for PAS′. The commercial hydraulic constraints use absorber $Re_L\le4.99$ and stripper $Re_L\ge5.01$, enforced at nodes with an independent node and midpoint regime check. The accepted designs also pass the wetting and pressure gradient audits. [Preflight records and flooding diagnostics](attempts/)

The reference enhancement closure uses 17 cosine-clustered axial nodes in each bed. The full design has 446 variables, 439 equalities and 106 inequalities per flash branch. Acceptance uses scaled primal violation ≤10⁻⁷ and independent stationarity and complementarity checks ≤10⁻⁶, with dual signs and bounds checked. The plant certificate uses the smaller of 1 W and 10⁻⁴ times reboiler duty for energy closure and 10⁻⁷ for relative material and charge closure. It also checks desorption direction, flash balances and local phase stability, rich-HX pressure along the heating path, the temperature envelope and positive exchanger approaches.

## Thermal and economic designs

Stage 1 minimizes specific reboiler duty at the admitted geometry. Stage 2 minimizes capture cost on the same geometry and with the same three free controls. Stage 3 frees the four column dimensions as well. The design vector is $d^*=(\alpha_{\rm lean},P_{\rm reb},\Delta T_{\rm HX},H_a,D_a,H_s,D_s)$. The cross-exchanger area $A_{\rm HX}$ follows from the heat load and terminal approaches. The search bounds are 0.14–0.36 mol/mol, 110–220 kPa, 3–25 K, and 8–35, 6–18, 4–25 and 2–10 m for the four packed dimensions in vector order.

| Stage | Model | Lean loading (mol/mol) | Kettle pressure (kPa) | HX hot approach (K) | Absorber H × D (m) | Stripper H × D (m) | Cross-HX area (m²) | Reboiler duty (GJ/t) | Cost (USD/t) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 Thermal | P0 | 0.31897 | 207.115 | 3.000 | 20 × 14 | 12 × 6.5 | 40,029 | 3.16516 | 55.81974 |
| 1 Thermal | PAS′ | 0.30525 | 213.078 | 3.619 | 20 × 14 | 12 × 6.5 | 36,736 | 3.13034 | 55.43865 |
| 2 Fixed geometry | P0 | 0.23966 | 184.825 | 4.897 | 20 × 14 | 12 × 6.5 | 15,071 | 3.29344 | 54.64446 |
| 2 Fixed geometry | PAS′ | 0.20575 | 182.224 | 5.235 | 20 × 14 | 12 × 6.5 | 14,476 | 3.25954 | 54.16762 |
| 3 Full design | P0 | 0.24701 | 186.242 | 4.825 | 8 × 13.606 | 12.379 × 5.359 | 16,451 | 3.39847 | 47.91630 |
| 3 Full design | PAS′ | 0.22152 | 185.182 | 5.029 | 8 × 13.490 | 11.187 × 5.265 | 16,721 | 3.34188 | 47.19561 |

| Stage | Model | Annualized CAPEX | Fixed O&M | Maintenance materials | LP steam | Electricity | Cooling water | MEA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 Thermal | P0 | 19.6507 | 8.1564 | 1.9982 | 18.9905 | 3.4596 | 0.4294 | 3.1350 |
| 1 Thermal | PAS′ | 19.5496 | 8.1251 | 1.9879 | 18.7816 | 3.4702 | 0.3892 | 3.1350 |
| 2 Fixed geometry | P0 | 18.4291 | 7.7704 | 1.8714 | 19.7602 | 3.2134 | 0.4650 | 3.1350 |
| 2 Fixed geometry | PAS′ | 18.2941 | 7.7287 | 1.8577 | 19.5568 | 3.1712 | 0.4241 | 3.1350 |
| 3 Full design | P0 | 13.5318 | 6.2282 | 1.3648 | 20.3904 | 2.7798 | 0.4863 | 3.1350 |
| 3 Full design | PAS′ | 13.3052 | 6.1579 | 1.3417 | 20.0508 | 2.7660 | 0.4390 | 3.1350 |

The cost terms are in 2018 USD/t CO₂ captured. The account ledger uses the catalog’s per-train or shared equipment basis, and the annualized totals cover all trains. The totals use the unrounded ledger. Moving from Stage 1 to Stage 2 cuts cross-HX area by about 62% for P0 and 61% for PAS′. The smaller exchanger and lower electricity costs more than offset the extra steam, saving 1.18 and 1.27 USD/t, respectively. Stage 3 saves another 6.73 and 6.97 USD/t as absorber shell and the B&V packing-volume proxy shrink and blower and pump loads change. Relative to P0 at Stage 3, PAS′ uses lower lean loading and kettle pressure, a wider HX approach, narrower beds and a shorter stripper. Its cross-HX is slightly larger. Of the 0.72 USD/t difference, 0.34 USD/t comes from LP steam and 0.23 USD/t from annualized capital. [Optima](thermal_vs_economic_optima.csv) · [Equipment accounts and cost ledger](account_breakdown_optima.csv)

Both Stage 3 designs reach the 8 m absorber height lower bound, the 393.149 K kettle and bottom-vapor ceiling and the 0.80 flooding cap in both beds. The physical multipliers for relaxing the shared flooding cap are 2.5460 and 2.5623 USD/t per unit flooding fraction in magnitude for P0 and PAS′. The Stage 2 continuation and both independent starts reached the selected flashing basin within 2.84 × 10⁻⁹ USD/t for P0 and 4.10 × 10⁻⁹ USD/t for PAS′, well inside the 0.05 USD/t agreement target. Those spreads describe reproducibility across starts within the tested basin. The higher-cost subcooled candidates from the selected starts reached flash incipience and were withheld from acceptance pending a one-sided check. [Basin comparisons](provenance.json) · [Branch ledger](attempt_summary.csv)

## Column geometry and cross-HX transfer

The receiver reoptimizes lean loading and kettle pressure with the donor's two packed heights, two diameters and cross-HX area frozen. The HX approach adjusts to satisfy fixed area. Under Owner Decision A2, reboiler, condenser, trim cooler, pumps and other auxiliary equipment may resize. The cost comparison uses each receiver's own incumbent, mesh and tariff basis.

| Thermodynamics on donor hardware | Same-basis result | Cost (USD/t) | Regret (USD/t) |
|---|---|---:|---:|
| PAS′ on P0 | Accepted flashing stationary point | 47.26783 | +0.0722 |
| P0 on PAS′ | No accepted point at the 0.80 flooding cap | Unresolved | Unresolved |

For P0 on PAS′ hardware, the flashing minimax probe minimized peak flooding with the cap relaxed. At the 393.149 K ceiling it reached a local minimum stripper peak of **0.83330** with absorber peak 0.81100, exceeding the 0.80 cap in both beds. The scaled equality residual was 1.41 × 10⁻¹⁰. Along the temperature ceiling the stripper-flooding derivative was near zero and the curvature was positive (80.64 per squared unit of lean loading), agreeing under step halving. These checks locate a local capacity obstruction on the flashing branch. Its 48.09 USD/t is the cost of a diagnostic point outside the canonical cap. The subcooled minimax probe missed equality closure with a scaled residual of 0.573. Canonical regret in this direction and a global lower bound on attainable flooding remain unresolved. [Transfer table](cross_evaluation_regret.csv) · [Flashing minimax](diagnosis/transfer_minimax.json) · [Tangent curvature](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/diagnosis/tangent_curvature_transfer_minimax.json) · [Subcooled probe](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/diagnosis/transfer_minimax_liquid.json)

## Stage 4 sensitivities

Each row varies one input and reoptimizes the seven-variable reference design. Costs and changes are in 2018 USD/t CO₂ captured relative to each model's Stage 3 incumbent.

| Change | P0 cost | P0 change | PAS′ cost | PAS′ change |
|---|---:|---:|---:|---:|
| Base (steam 6 USD/GJ, FCF 0.0707, MEA 1.5 kg/t, kettle ceiling 393.149 K, flood cap 0.80) | 47.9163 | 0 | 47.1956 | 0 |
| Steam 3 USD/GJ | 37.5747 | −10.3416 | 37.0292 | −10.1664 |
| Steam 10 USD/GJ | 61.5426 | +13.6264 | 60.5970 | +13.4013 |
| FCF 0.10 | 53.5086 | +5.5923 | 52.6950 | +5.4994 |
| FCF 0.13 | 59.2088 | +11.2925 | 58.3020 | +11.1064 |
| MEA loss 0.5 kg/t | 45.2102 | −2.7061 | 44.4894 | −2.7062 |
| MEA loss 3.0 kg/t | 51.7843 | +3.8680 | 51.0636 | +3.8680 |
| Kettle ceiling 383.15 K | 49.8922 | +1.9759 | 48.9738 | +1.7782 |
| Kettle ceiling 388.15 K | 48.7930 | +0.8767 | 47.9825 | +0.7869 |
| Flood cap 0.70 | 48.2578 | +0.3415 | 47.5372 | +0.3416 |
| Include compression/drying and aftercooling | 57.9665 | +10.0502 | 57.2458 | +10.0502 |

Steam and FCF dominate the tested cost variation. The MEA sweep changes purchases and the B&V/IDAES equipment account 17.3 driver together. Lowering the flood cap to 0.70 expands both column diameters in each model. Lowering the kettle ceiling decreases the selected pressure, increases stripper size and raises reboiler duty. PAS′ retains its lower cost throughout these one-at-a-time scenarios. Adding compression/drying increases either design's cost by 10.05 USD/t using the B31B compression, drying and cooling proxies. The toggle uses a fixed compression load on the common capture basis and does not establish a pressure-dependent compression trade-off. [Sensitivity designs and deltas](sensitivity_summary.csv)

The signed ceiling quantities below retain the meanings of the two CSV fields. At the lower ceilings, only the kettle cap is active and a negative `kettle_only_relaxation_usd_per_t_k` measures the cost derivative for increasing that limit. At 393.149 K, the independent bottom-vapor trial bound is also active and tied to the kettle by an equality. The identifiable `common_ceiling_usd_per_t_k` is the cost increase per kelvin of tightening both active bounds together. The kettle-only entry is unavailable at that point.

| Kettle ceiling (K) | P0 kettle-only relaxation | PAS′ kettle-only relaxation | P0 common tightening | PAS′ common tightening |
|---|---:|---:|---:|---:|
| 383.15 | −0.249679 | −0.222643 | — | — |
| 388.15 | −0.195632 | −0.176094 | — | — |
| 393.149 | — | — | +0.156626 | +0.140049 |

All derivatives are in USD/t/K and apply locally to the stated perturbation. The ceiling sweep limits operating temperature. MEA loss is a separate prescribed input.

## Discretization and alternate-film checks

| Reoptimized 33 × 33 design | Cost (USD/t) | Change from 17 × 17 (USD/t) | Mesh target |
|---|---:|---:|---|
| P0 | 47.92219 | +0.00589 | Pass |
| PAS′ | 47.20124 | +0.00563 | Pass |

The larger shift is about 17 times smaller than the 0.10 USD/t target. The full refined problem has 830 variables, 823 equalities and 202 inequalities per branch. The cost ordering and all seven numerical signs of the PAS′ minus P0 design shifts survive refinement. Both absorber heights are at the same 8 m bound at reported precision. [Mesh and film verification](mesh_and_closure_verification.csv)

At each refined solution, the paired check fixes column dimensions, HX area, lean loading and kettle pressure and switches to a finite-rate absorber film (`finite_rate_film`) and equilibrium-manifold stripper film (`equilibrium_manifold`). Neither case received a certificate at the 0.80 flooding cap. With hydraulic caps relaxed, the fixed-design P0 loop closes at a scaled residual of **1.70 × 10⁻¹⁰** and gives **4.279 GJ/t** and **54.23 USD/t**, with peaks of **0.8123** in the absorber and **0.9649** in the stripper. A separate fixed-hardware P0 absorber probe reached the 0.80 cap near lean loading 0.23189 mol/mol, below the 0.24722 mol/mol refined design setting. The closed P0 point identifies excess flooding under the alternate closure. A linearized equality correction from the rejected PAS′ flashing iterate estimates peaks of **0.8122** and **0.9630**. It is a diagnostic prediction without a closed fixed-design PAS′ solve. These checks leave alternate-film economic ordering and reoptimized design unresolved. [Relaxed P0 loop](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/diagnosis/film_closed_33_relaxed.json) · [P0 absorber cap probe](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/diagnosis/absorber_loading_at_cap.json) · [PAS′ film attempt](attempts/PAS_prime_film_33x33.json)

## Retained results and replay

The campaign accepted **35 of 38 canonical cases**. The three rejected cases are [P0 transfer on PAS′ hardware](attempts/P0_stage3_transfer_regret.json) (`P0_stage3_transfer_regret`), [P0 alternate film](attempts/P0_film_33x33.json) (`P0_film_33x33`), and [PAS′ alternate film](attempts/PAS_prime_film_33x33.json) (`PAS_prime_film_33x33`). The original-geometry diagnostics are outside that count. Across accepted selected cases, the maximum scaled primal residual was 8.13 × 10⁻⁸, scaled stationarity 3.98 × 10⁻⁸ and scaled complementarity 1.76 × 10⁻⁷. The largest absolute plant energy error was 9.95 × 10⁻⁵ W, largest relative material error 5.19 × 10⁻¹⁴ and largest normalized charge defect 3.64 × 10⁻¹⁴. The minimum cold HX approach was 2.00 K. The smallest rich-HX margin on the checked heating paths exceeded 50 kPa.

The accepted designs are **KKT-verified stationary points** of the discretized reference model on their tested smooth branches. Global optimality is uncertified. The flash stability certificate is local and its scope excludes a global tangent-plane scan. The Engine's declared 313.15–353.15 K working-range advisory applies to high-temperature stripper evaluations. These states fall inside the modeled commercial temperature bounds and extend above the advisory fit interval. The absolute costs and the P0–PAS′ difference are conditional on the adopted thermodynamics, film closure, hydraulic correlation, boundary and conceptual cost proxies.

Figures use the retained designs and ledgers. [Thermal and economic cost breakdown](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/cost_breakdown_thermal_vs_economic.png) ([PDF](cost_breakdown_thermal_vs_economic.pdf)) · [Design, active limits and transfer regret](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/optimal_design_and_regret.png) ([PDF](optimal_design_and_regret.pdf)) · [Cost and design sensitivities](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/economic_optimization/issue127-pre-cleanup/analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/sensitivity_tornado_and_ceiling.png) ([PDF](sensitivity_tornado_and_ceiling.pdf))

The [attempt summary](attempt_summary.csv) indexes the canonical and rejected branch records. The [attempts directory](attempts/) preserves seeds, primal states, status, available multipliers and case identities. The [diagnosis directory](diagnosis/) holds the separate failure probes. The [provenance file](provenance.json) records the locked Engine wheel, bundle inputs, case specifications, source identities and selected starts.

Exact campaign replay requires the historical `epcsaft 0.1.2` wheel (`38fba6d496b64f932c3235359f86fc4ffa7393cf`, SHA-256 `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`), so run the campaign commands below from a checkout at historical commit `6e5a9f7a` (prior to the #119 `v0.2.2` migration) after `bash scripts/setup_environment.sh`. Set `EPCSAFT_HSL_LIBRARY` to the local licensed MA57 library before running the campaign. The two models must pass preflight before either continues. The branch budgets default to 600 s and 900 s on the refined mesh. Native property and derivative evaluations contribute to the repeated work in the branch solves. Continuation from the admitted cases, reusing the incumbent across the sensitivity spokes and limiting the finer mesh to the comparison cases reduce that work while retaining the reported comparison. Use a fresh output directory to preserve the retained files.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
study=analyses/economic_optimization/scripts/paper2_b31b_cost_opt
mkdir -p .pse-runs/economic_optimization
replay=$(mktemp -d .pse-runs/economic_optimization/b31b.XXXXXX)

for slice in preflight_diagnostic preflight stage1_2 stage3 stage3_multistart \
             stage3_regret stage4_tariffs stage4_limits stage4_boundary stage4_mesh stage4_film; do
  for model in P0 PAS_prime; do
    uv run --frozen python "$study/run.py" --model "$model" --slice "$slice" --output-dir "$replay" ||
      printf '%s %s returned nonzero. Inspect the attempt ledger.\n' "$model" "$slice" >&2
  done
done

uv run --frozen python "$study/summarize.py" --output-dir "$replay"
```

The current renderer reads the retained tables, accepted states and
diagnosis. The summarizer can also rebuild its tables from the retained
attempts. Both write to ignored scratch by default.

```bash
uv run --frozen python analyses/economic_optimization/scripts/paper2_b31b_cost_opt/plot.py
uv run --frozen python analyses/economic_optimization/scripts/paper2_b31b_cost_opt/summarize.py
```

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
