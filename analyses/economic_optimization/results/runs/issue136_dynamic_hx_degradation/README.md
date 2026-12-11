# B31B dynamic heat transfer and kettle MEA degradation

At 33 nodes per bed, dynamic heat transfer raised capture cost by 2.48–3.15 USD/t across the three solvent models. Degradation lowered cost by 2.65–2.66 USD/t as modeled makeup fell from 1.50 to 0.516–0.521 kg/t. Applying both closures changed reoptimized cost by +0.486 USD/t for Baseline, −0.070 USD/t for Full-Range, −0.185 USD/t for PAS′-SO. Combined reboiler areas were 5.9–7.2 times the standard areas.

The four-train B31B comparison fixes 90% dry CO₂ capture and a 0.80 flood cap for the absorber and stripper. The Stage 3 cases use the same inlet gas, 30 wt% unloaded solvent, 393.149 K kettle ceiling, enhancement-reference films, and capture-island boundary as the standard Issue #135 comparison. Each case reoptimizes the same seven design variables. Costs are in 2018 USD per tonne of captured CO₂.

## Reoptimized cases at 33 nodes per bed

| Solvent | Case | $/t | Δ $/t vs standard | Reboiler GJ/t | Kettle Pa | Kettle K | Δ K vs standard | Thermal MEA kg/t | Total MEA kg/t | MEA $/t | Scaled KKT | Energy W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Standard | 47.922 | +0.000 | 3.3994 | 186287.0 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 1.50e-08 | 5.10e-06 |
| Baseline | Dynamic U | 51.071 | +3.149 | 3.4491 | 180039.2 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 1.90e-08 | 4.50e-06 |
| Baseline | Degradation | 45.275 | -2.647 | 3.4000 | 186075.0 | 393.1490 | +0.0000 | 0.02085 | 0.52085 | 1.0886 | 1.21e-07 | 1.79e-07 |
| Baseline | Combined | 48.408 | +0.486 | 3.4496 | 179999.0 | 393.1490 | +0.0000 | 0.01514 | 0.51514 | 1.0766 | 5.17e-08 | -3.07e-06 |
| Full-Range | Standard | 47.201 | +0.000 | 3.3428 | 185215.9 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 6.35e-09 | -5.07e-07 |
| Full-Range | Dynamic U | 49.801 | +2.600 | 3.3891 | 178738.5 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 3.78e-08 | -4.65e-06 |
| Full-Range | Degradation | 44.546 | -2.656 | 3.3435 | 184970.5 | 393.1490 | +0.0000 | 0.01786 | 0.51786 | 1.0823 | 2.03e-08 | -3.04e-06 |
| Full-Range | Combined | 47.132 | -0.070 | 3.3895 | 178691.0 | 393.1490 | +0.0000 | 0.01278 | 0.51278 | 1.0717 | 1.38e-09 | 1.28e-06 |
| PAS′-SO | Standard | 48.062 | +0.000 | 3.4232 | 182193.3 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 5.62e-09 | 5.19e-06 |
| PAS′-SO | Dynamic U | 50.546 | +2.484 | 3.4495 | 178471.4 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 6.36e-08 | 2.95e-06 |
| PAS′-SO | Degradation | 45.402 | -2.660 | 3.4234 | 182070.1 | 393.1490 | +0.0000 | 0.01619 | 0.51619 | 1.0788 | 6.87e-08 | -2.26e-06 |
| PAS′-SO | Combined | 47.877 | -0.185 | 3.4498 | 178435.3 | 393.1490 | +0.0000 | 0.01291 | 0.51291 | 1.0720 | 5.57e-08 | 1.82e-06 |

All 12 reoptimized cases held the kettle at 393.149 K to the displayed precision. Degradation alone lowered kettle pressure by 0.12–0.25 kPa. Adding degradation to Dynamic U lowered it by 0.04–0.05 kPa. The combined pressure fell by 3.76–6.52 kPa from Standard.

## Exchanger sizing

Each entry is effective overall U in W/(m²·K) followed by area in m² per train. The effective U is the sum of the zone duties divided by their LMTDs, divided by total area.

| Solvent | Case | Cross HX U / A | Reboiler U / A | Condenser U / A | Trim cooler U / A |
| --- | --- | --- | --- | --- | --- |
| Baseline | Standard | 1000.00 / 16493.3 | 1050.00 / 1489.8 | 375.00 / 1175.5 | 850.00 / 159.0 |
| Baseline | Dynamic U | 581.18 / 15610.6 | 148.47 / 10689.7 | 596.54 / 616.3 | 485.04 / 418.3 |
| Baseline | Degradation | 1000.00 / 16316.9 | 1050.00 / 1490.0 | 375.00 / 1175.7 | 850.00 / 159.7 |
| Baseline | Combined | 580.74 / 15546.5 | 148.81 / 10667.1 | 596.48 / 616.2 | 485.37 / 419.2 |
| Full-Range | Standard | 1000.00 / 16753.2 | 1050.00 / 1465.0 | 375.00 / 1090.5 | 850.00 / 122.9 |
| Full-Range | Dynamic U | 575.23 / 16807.4 | 176.07 / 8857.3 | 576.42 / 600.8 | 460.51 / 354.0 |
| Full-Range | Degradation | 1000.00 / 16580.6 | 1050.00 / 1465.3 | 375.00 / 1091.0 | 850.00 / 123.4 |
| Full-Range | Combined | 574.75 / 16744.5 | 176.51 / 8836.6 | 576.39 / 600.8 | 460.84 / 354.8 |
| PAS′-SO | Standard | 1000.00 / 14660.4 | 1050.00 / 1500.2 | 375.00 / 1137.7 | 850.00 / 161.9 |
| PAS′-SO | Dynamic U | 583.34 / 16054.7 | 177.89 / 8923.1 | 585.71 / 608.1 | 481.31 / 392.7 |
| PAS′-SO | Degradation | 1000.00 / 14551.8 | 1050.00 / 1500.3 | 375.00 / 1137.6 | 850.00 / 162.4 |
| PAS′-SO | Combined | 582.92 / 16000.8 | 178.23 / 8906.5 | 585.66 / 608.0 | 481.54 / 393.4 |

The passage areas, tube dimensions, baffle ratios, wall conductivity and fouling resistances are declared in [provenance.json](provenance.json). Wall, film and fouling resistances use the outside tube area basis. The rich-solution and trim tubes use Gnielinski. The lean solution and cooling water use the Bell–Delaware 30° triangular-bank shell film with smooth Reynolds-regime joins for the Taborek Colburn coefficients at Re = 10, 100 and 1,000. The two highest ranges share the same Colburn coefficients. The pitch factor uses a₃ = 1.450 and a₄ = 0.519 across all five ranges. [Gnielinski](https://doi.org/10.1016/j.ijheatmasstransfer.2013.04.015) · [Taborek coefficients, Engineering Data Book III, Table 3.1](https://files.engineering.com/files/e01daa74-5d7f-4923-a8fc-fa05132408b2/WOLVERINE_Single_Phase_Shell-Side_Flow_and_Heat_Transfer.pdf#page=13)

The reboiler assigns 1/7.9 of the steam duty to desuperheating with a Gnielinski film and the remainder to condensation with the Shah (1979) pure-fluid film. The solution-side Rohsenow calculation solves for wall heat flux with Csf = 0.013 and a Prandtl exponent of 1.7. Native ePC-SAFT enthalpy derivatives supply solvent and wet-vapor heat capacities. Cooling water, steam condensate and overhead condensate films use mass-specific heat capacities of 4,184, 4,290 and 4,184 J/(kg·K), respectively. Loaded MEA conductivity uses the continued 30–50 °C correlation. [Rohsenow](https://doi.org/10.1115/1.4015984) · [IAPWS](https://iapws.org/documents/release)

The overhead condenser uses Gnielinski for the sensible-only section. The constant-water-latent-heat dew glide, anchored at the solved outlet, sets the intermediate temperatures. Each zone duty comes from the native ePC-SAFT vapor-plus-condensate enthalpy drop across its boundaries. The midpoint contains half the reflux as liquid, and the outlet contains the full reflux. The guarded duty shares partition the solved condenser duty and the cooling-water temperature rise. For each condensation section, the Bell–Ghaly resistance adds the vapor sensible fraction divided by the Shah (2022) Eq. 25 Dittus–Boelter film, which uses total mass flux and vapor properties. The other term is the reciprocal of the Shah (1979) pure-water condensation film. The sensible fraction is the native vapor enthalpy drop at the mean zone vapor flow divided by the total zone duty. These areas screen the declared geometry. [Shah (2022), Eqs. 23–25](https://doi.org/10.3390/inventions7040114)

The following 33-node Combined cases compare both implementations after reoptimization.

| Solvent | Condenser U before → after, W/(m²·K) | Condenser area before → after, m²/train | Capture-cost change, USD/t |
| --- | ---: | ---: | ---: |
| Baseline | 498.61 → 596.48 | 722.5 → 616.2 | −0.0307 |
| Full-Range | 483.30 → 576.39 | 702.8 → 600.8 | −0.0295 |
| PAS′-SO | 490.55 → 585.66 | 711.8 → 608.0 | −0.0300 |

The Baseline Combined hot and cold condensation duties moved from 9.215 and 9.947 MW to 8.580 and 10.596 MW.

At the previous Baseline Combined state, the updated condenser increased effective U from 498.61 to 596.31 W/(m²·K) and reduced area from 722.5 to 616.1 m²/train. The fixed-state capture-cost change was −0.0307 USD/t.

## Fixed design compared with reoptimization

Fixed points use each standard 33-node design. Every cost difference uses that model's accepted standard 33-node case. Account 17.3 uses the original B&V driver convention with the plant-wide purchase flow applied to each train's account.

| Solvent | Case | Fixed Δ $/t | Reoptimized Δ $/t | Fixed 17.3 kg/h | Reoptimized 17.3 kg/h |
| --- | --- | --- | --- | --- | --- |
| Baseline | Dynamic U | +3.7536 | +3.1486 | 335.493 | 335.493 |
| Baseline | Degradation | -2.6468 | -2.6470 | 116.537 | 116.495 |
| Baseline | Combined | +1.1075 | +0.4858 | 116.537 | 115.216 |
| Full-Range | Dynamic U | +3.1380 | +2.6000 | 335.493 | 335.493 |
| Full-Range | Degradation | -2.6553 | -2.6555 | 115.866 | 115.825 |
| Full-Range | Combined | +0.4832 | -0.0695 | 115.866 | 114.690 |
| PAS′-SO | Dynamic U | +2.8044 | +2.4839 | 335.493 | 335.493 |
| PAS′-SO | Degradation | -2.6601 | -2.6603 | 115.475 | 115.451 |
| PAS′-SO | Combined | +0.1448 | -0.1853 | 115.475 | 114.719 |

## Thermal and oxidative sensitivity

The sensitivity points use the certified 33-node Combined design. The 5-minute reference inventory is the per-train apparent MEA mass throughput multiplied by 300 s. The independent oxidative scenario uses 0.5 kg/t with endpoints at 0.3 and 1.5 kg/t. Oxygen, dissolved metal and inhibitor conditions are unspecified for this scenario. The thermal law is calibrated at 135 °C and 0.4 mol CO₂/mol MEA to 7.0→6.3 mol/kg water after fourteen days. At 120 °C the law predicts 2.657% loss at the same loading. The upper scenario multiplies the rate to reach 4.3%, the rounded Table 1 observation. At 135 °C the law predicts 5.13% and 12.34% at loadings 0.2 and 0.5, versus approximately 7.14% and 21.43% from the Table 1 concentrations. The reduced dependence is a sensitivity model around 30 wt% MEA, roughly 0.2–0.5 loading and the 100–135 °C comparison conditions. Davis and Rochelle's 108 °C simulation estimated 80 g/t total, of which about 27 g/t came from packing. A kettle-only screen would miss one-third in that source example. [Davis and Rochelle](https://doi.org/10.1016/j.egypro.2009.01.045) · [Goff and Rochelle](https://doi.org/10.1021/ie0400245)

| Solvent | Case | Residence min | Oxidative kg/t | Rate multiplier | Thermal kg/t | Total kg/t | MEA $/t | Capture $/t | Δ $/t vs Combined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Combined base | 5 | 0.50 | 1.0000 | 0.01514 | 0.51514 | 1.0766 | 48.4080 | +0.0000 |
| Baseline | Residence 2 min | 2 | 0.50 | 1.0000 | 0.00605 | 0.50605 | 1.0577 | 48.3824 | -0.0256 |
| Baseline | Residence 10 min | 10 | 0.50 | 1.0000 | 0.03027 | 0.53027 | 1.1083 | 48.4506 | +0.0426 |
| Baseline | Oxidative 0.3 kg/t | 5 | 0.30 | 1.0000 | 0.01514 | 0.31514 | 0.6586 | 47.8346 | -0.5734 |
| Baseline | Oxidative 1.5 kg/t | 5 | 1.50 | 1.0000 | 0.01514 | 1.51514 | 3.1666 | 51.1107 | +2.7027 |
| Baseline | Table 1 upper rate | 5 | 0.50 | 1.6321 | 0.02470 | 0.52470 | 1.0966 | 48.4349 | +0.0269 |
| Full-Range | Combined base | 5 | 0.50 | 1.0000 | 0.01278 | 0.51278 | 1.0717 | 47.1317 | +0.0000 |
| Full-Range | Residence 2 min | 2 | 0.50 | 1.0000 | 0.00511 | 0.50511 | 1.0557 | 47.1101 | -0.0216 |
| Full-Range | Residence 10 min | 10 | 0.50 | 1.0000 | 0.02556 | 0.52556 | 1.0984 | 47.1677 | +0.0360 |
| Full-Range | Oxidative 0.3 kg/t | 5 | 0.30 | 1.0000 | 0.01278 | 0.31278 | 0.6537 | 46.5581 | -0.5736 |
| Full-Range | Oxidative 1.5 kg/t | 5 | 1.50 | 1.0000 | 0.01278 | 1.51278 | 3.1617 | 49.8350 | +2.7033 |
| Full-Range | Table 1 upper rate | 5 | 0.50 | 1.6321 | 0.02086 | 0.52086 | 1.0886 | 47.1545 | +0.0228 |
| PAS′-SO | Combined base | 5 | 0.50 | 1.0000 | 0.01291 | 0.51291 | 1.0720 | 47.8767 | +0.0000 |
| PAS′-SO | Residence 2 min | 2 | 0.50 | 1.0000 | 0.00517 | 0.50517 | 1.0558 | 47.8549 | -0.0219 |
| PAS′-SO | Residence 10 min | 10 | 0.50 | 1.0000 | 0.02583 | 0.52583 | 1.0990 | 47.9131 | +0.0364 |
| PAS′-SO | Oxidative 0.3 kg/t | 5 | 0.30 | 1.0000 | 0.01291 | 0.31291 | 0.6540 | 47.3031 | -0.5736 |
| PAS′-SO | Oxidative 1.5 kg/t | 5 | 1.50 | 1.0000 | 0.01291 | 1.51291 | 3.1620 | 50.5799 | +2.7032 |
| PAS′-SO | Table 1 upper rate | 5 | 0.50 | 1.6321 | 0.02107 | 0.52107 | 1.0890 | 47.8997 | +0.0230 |

## Mesh and multistart certificates

For Standard the mesh column is the absolute capture-cost shift. For each other mode it is the absolute change in its cost difference from the same-mesh Standard. The acceptance levels are $0.10/t for the paired mesh delta and $0.05/t for the two-start spread. Starts use the least-cost certified phase on each initialization. The raw phase attempts are retained.

| Solvent | Case | 17→33 $/t | 17 starts | 17 spread $/t | 33 starts | 33 spread $/t |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | Standard | 0.00589 | 2 | 0.00000 | 2 | 0.00000 |
| Baseline | Dynamic U | 0.00225 | 2 | 0.00000 | 2 | 0.00000 |
| Baseline | Degradation | 0.00013 | 2 | 0.00000 | 2 | 0.00000 |
| Baseline | Combined | 0.00232 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Standard | 0.00563 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Dynamic U | 0.00051 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Degradation | 0.00008 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Combined | 0.00056 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Standard | 0.00571 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Dynamic U | 0.00206 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Degradation | 0.00010 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Combined | 0.00212 | 2 | 0.00000 | 2 | 0.00000 |

24/24 reoptimized mesh-by-mode cases and 12/12 at 33 nodes are certified. The largest scaled primal and KKT defects among the reoptimized cases are 6.32e-08 and 1.21e-07. The largest relative material and charge defects are 2.26e-15 and 2.99e-14. The largest absolute overall energy defect is 1.72e-05 W. The run records 120 attempts with 2.24 h summed serial worker wall time. The coupled column and recycle solves dominate runtime. Same-branch continuation and fixed designs for loss sensitivity avoid additional geometry searches.

120/120 attempts reached IPOPT's success status. 48/48 subcooled attempts reached incipience and 0 subcooled attempts obtained paired one-sided certificates. The accepted candidates support a local comparison across the explored starts. All attempts retain their original status and numerical fields in [attempt_summary.csv](attempt_summary.csv).

The slowest attempt, Baseline dynamic_u_33_independent on the subcooled branch, used 400 s of worker wall time.

Slice 2 remains gated on the upstream Amine-Thermodynamics five-component volatile-MEA vapor parameter packet. The Slice 1 cost model prices MEA loss and retains the original recycle component and energy balances.

## Reproduction

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export EPCSAFT_HSL_LIBRARY="<local MA57 shared library>"
scripts=analyses/economic_optimization/scripts/issue136_dynamic_hx_degradation
campaign=.pse-runs/economic_optimization/issue136_dynamic_hx_degradation/campaign_v2
uv run --frozen python "$scripts/run.py" --output "$campaign"
uv run --frozen python "$scripts/summarize.py" "$campaign" "${campaign%/campaign_v2}/retained_v2"
```

Use the clean source commit specified in [provenance.json](provenance.json). The archive contains worker and collector outputs, checkpoints, logs, requests, and branch selection metadata. The condensed comparisons are in [summary.csv](summary.csv) and numerical gates are in [verification.txt](verification.txt).

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
