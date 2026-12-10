# B31B dynamic heat transfer and kettle MEA degradation

At 33 nodes per bed, dynamic heat transfer raised capture cost by $2.51–$3.18/t across the three solvent models. The degradation scenarios lowered cost by $2.65–$2.66/t, mainly because the modeled makeup rate fell from 1.50 to 0.52 kg/t. Applying both closures changed reoptimized cost by +$0.517/t for Baseline, −$0.040/t for Full-Range and −$0.155/t for PAS′-SO. The combined reboiler area rose about sixfold to sevenfold across the three models.

The four-train B31B comparison fixes 90% dry CO₂ capture and a 0.80 flood cap for the absorber and stripper. The Stage 3 cases use the same inlet gas, 30 wt% unloaded solvent, 393.149 K kettle ceiling, enhancement-reference films, and capture-island boundary as the standard Issue #135 comparison. Each case reoptimizes the same seven design variables. Costs are in 2018 USD per tonne of captured CO₂.

## Reoptimized cases at 33 nodes per bed

| Solvent | Case | $/t | Δ $/t vs standard | Reboiler GJ/t | Kettle Pa | Kettle K | Δ K vs standard | Thermal MEA kg/t | Total MEA kg/t | MEA $/t | Scaled KKT | Energy W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Standard | 47.922 | +0.000 | 3.3994 | 186287.0 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 1.50e-08 | 5.10e-06 |
| Baseline | Dynamic U | 51.102 | +3.179 | 3.4493 | 180036.3 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 3.59e-08 | 5.07e-07 |
| Baseline | Degradation | 45.275 | -2.647 | 3.4000 | 186075.0 | 393.1490 | +0.0000 | 0.02085 | 0.52085 | 1.0886 | 1.21e-07 | 1.79e-07 |
| Baseline | Combined | 48.439 | +0.517 | 3.4498 | 179996.1 | 393.1490 | +0.0000 | 0.01513 | 0.51513 | 1.0766 | 8.15e-08 | -2.24e-06 |
| Full-Range | Standard | 47.201 | +0.000 | 3.3428 | 185215.9 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 6.35e-09 | -5.07e-07 |
| Full-Range | Dynamic U | 49.831 | +2.630 | 3.3893 | 178735.9 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 3.73e-08 | 2.32e-06 |
| Full-Range | Degradation | 44.546 | -2.656 | 3.3435 | 184970.5 | 393.1490 | +0.0000 | 0.01786 | 0.51786 | 1.0823 | 2.03e-08 | -3.04e-06 |
| Full-Range | Combined | 47.161 | -0.040 | 3.3897 | 178688.4 | 393.1490 | +0.0000 | 0.01278 | 0.51278 | 1.0717 | 1.15e-08 | 1.67e-06 |
| PAS′-SO | Standard | 48.062 | +0.000 | 3.4232 | 182193.3 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 5.62e-09 | 5.19e-06 |
| PAS′-SO | Dynamic U | 50.576 | +2.514 | 3.4497 | 178468.7 | 393.1490 | +0.0000 | — | 1.50000 | 3.1350 | 1.32e-08 | 2.77e-06 |
| PAS′-SO | Degradation | 45.402 | -2.660 | 3.4234 | 182070.1 | 393.1490 | +0.0000 | 0.01619 | 0.51619 | 1.0788 | 6.87e-08 | -2.26e-06 |
| PAS′-SO | Combined | 47.907 | -0.155 | 3.4500 | 178432.6 | 393.1490 | +0.0000 | 0.01291 | 0.51291 | 1.0720 | 7.86e-08 | 9.24e-07 |

All 12 reoptimized cases held the kettle at 393.149 K to the displayed precision. Degradation alone lowered kettle pressure by 0.12–0.25 kPa, and adding degradation to Dynamic U lowered it by 0.036–0.048 kPa. The combined pressure fell by 3.76–6.53 kPa from Standard, so dynamic sizing accounted for most of that pressure shift.

## Exchanger sizing

Each entry is effective overall U in W/(m²·K) followed by area in m² per train. The effective U is the sum of the zone duties divided by their LMTDs, divided by total area.

| Solvent | Case | Cross HX U / A | Reboiler U / A | Condenser U / A | Trim cooler U / A |
| --- | --- | --- | --- | --- | --- |
| Baseline | Standard | 1000.00 / 16493.3 | 1050.00 / 1489.8 | 375.00 / 1175.5 | 850.00 / 159.0 |
| Baseline | Dynamic U | 581.12 / 15563.7 | 148.50 / 10688.6 | 498.65 / 722.6 | 485.44 / 419.3 |
| Baseline | Degradation | 1000.00 / 16316.9 | 1050.00 / 1490.0 | 375.00 / 1175.7 | 850.00 / 159.7 |
| Baseline | Combined | 580.67 / 15499.5 | 148.84 / 10666.0 | 498.61 / 722.5 | 485.77 / 420.2 |
| Full-Range | Standard | 1000.00 / 16753.2 | 1050.00 / 1465.0 | 375.00 / 1090.5 | 850.00 / 122.9 |
| Full-Range | Dynamic U | 575.18 / 16768.0 | 176.09 / 8856.6 | 483.31 / 702.9 | 460.87 / 354.8 |
| Full-Range | Degradation | 1000.00 / 16580.6 | 1050.00 / 1465.3 | 375.00 / 1091.0 | 850.00 / 123.4 |
| Full-Range | Combined | 574.70 / 16704.9 | 176.53 / 8835.9 | 483.30 / 702.8 | 461.20 / 355.6 |
| PAS′-SO | Standard | 1000.00 / 14660.4 | 1050.00 / 1500.2 | 375.00 / 1137.7 | 850.00 / 161.9 |
| PAS′-SO | Dynamic U | 583.28 / 16013.0 | 177.92 / 8922.2 | 490.59 / 711.9 | 481.65 / 393.5 |
| PAS′-SO | Degradation | 1000.00 / 14551.8 | 1050.00 / 1500.3 | 375.00 / 1137.6 | 850.00 / 162.4 |
| PAS′-SO | Combined | 582.86 / 15959.0 | 178.26 / 8905.7 | 490.55 / 711.8 | 481.89 / 394.2 |

The passage areas, tube dimensions, baffle ratios, wall conductivity and fouling resistances are declared in [provenance.json](provenance.json). The common 25.4 mm outside-diameter wall and film resistances are rated on the outside tube area. The rich solution and trim service use Gnielinski tube films. The lean solution and cooling water use Bell–Delaware baffled-shell films. The kettle uses the existing steam desuperheat duty split with Gnielinski and a Shah condensation film on the steam tube side. The solution side uses the Rohsenow relation with Csf = 0.013 as a water/stainless scenario for MEA and a Prandtl exponent of 1.7. The calculation solves the wall heat flux against the boiling film and other resistances. The overhead sizes a sensible-only section and two condensation sections with CO₂/H₂O composition varying by condensation increment. The water dew glide uses a constant latent-heat estimate anchored at the solved outlet and the Bell–Ghaly correction weights each vapor resistance by its sensible duty fraction. Native ePC-SAFT enthalpy actions supply solvent and wet vapor heat capacities. Utility water and saturated steam condensate use 4,184 and 4,290 J/(kg·K). Loaded MEA conductivity uses the repository's continued 30–50 °C correlation. These areas screen the declared geometry and require mixture and vendor design data for absolute validation. [Gnielinski](https://doi.org/10.1016/j.ijheatmasstransfer.2013.04.015) · [Bell–Delaware](https://www.sciencedirect.com/science/article/pii/S0263876205727301) · [Rohsenow](https://doi.org/10.1115/1.4015984) · [Shah and Bell–Ghaly](https://doi.org/10.3390/inventions7040114) · [IAPWS](https://iapws.org/documents/release)

## Fixed design compared with reoptimization

Fixed points use each standard 33-node design. Every cost difference uses that model's accepted standard 33-node case. Account 17.3 uses the original B&V driver convention with the plant-wide purchase flow applied to each train's account.

| Solvent | Case | Fixed Δ $/t | Reoptimized Δ $/t | Fixed 17.3 kg/h | Reoptimized 17.3 kg/h |
| --- | --- | --- | --- | --- | --- |
| Baseline | Dynamic U | +3.7853 | +3.1794 | 335.493 | 335.493 |
| Baseline | Degradation | -2.6468 | -2.6470 | 116.537 | 116.495 |
| Baseline | Combined | +1.1392 | +0.5165 | 116.537 | 115.215 |
| Full-Range | Dynamic U | +3.1683 | +2.6296 | 335.493 | 335.493 |
| Full-Range | Degradation | -2.6553 | -2.6555 | 115.866 | 115.825 |
| Full-Range | Combined | +0.5136 | -0.0400 | 115.866 | 114.689 |
| PAS′-SO | Dynamic U | +2.8353 | +2.5139 | 335.493 | 335.493 |
| PAS′-SO | Degradation | -2.6601 | -2.6603 | 115.475 | 115.451 |
| PAS′-SO | Combined | +0.1757 | -0.1552 | 115.475 | 114.718 |

## Thermal and oxidative sensitivity

The sensitivity points use the certified 33-node Combined design. The 5-minute reference inventory is the per-train apparent MEA mass throughput multiplied by 300 s. The independent oxidative scenario uses 0.5 kg/t with endpoints at 0.3 and 1.5 kg/t. Oxygen, dissolved metal and inhibitor conditions are unspecified for this scenario. The thermal law is calibrated at 135 °C and 0.4 mol CO₂/mol MEA to 7.0→6.3 mol/kg water after fourteen days. At 120 °C the law predicts 2.657% loss at the same loading. The upper scenario multiplies the rate to reach 4.3%, the rounded Table 1 observation. At 135 °C the law predicts 5.13% and 12.34% at loadings 0.2 and 0.5, versus approximately 7.14% and 21.43% from the Table 1 concentrations. The reduced dependence is a sensitivity model around 30 wt% MEA, roughly 0.2–0.5 loading and the 100–135 °C comparison conditions. Davis and Rochelle's 108 °C simulation estimated 80 g/t total, of which about 27 g/t came from packing. A kettle-only screen would miss one-third in that source example. [Davis and Rochelle](https://doi.org/10.1016/j.egypro.2009.01.045) · [Goff and Rochelle](https://doi.org/10.1021/ie0400245)

| Solvent | Case | Residence min | Oxidative kg/t | Rate multiplier | Thermal kg/t | Total kg/t | MEA $/t | Capture $/t | Δ $/t vs Combined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Combined base | 5 | 0.50 | 1.0000 | 0.01513 | 0.51513 | 1.0766 | 48.4387 | 0.0000 |
| Baseline | Residence 2 min | 2 | 0.50 | 1.0000 | 0.00605 | 0.50605 | 1.0577 | 48.4131 | -0.0256 |
| Baseline | Residence 10 min | 10 | 0.50 | 1.0000 | 0.03026 | 0.53026 | 1.1083 | 48.4813 | +0.0426 |
| Baseline | Oxidative 0.3 kg/t | 5 | 0.30 | 1.0000 | 0.01513 | 0.31513 | 0.6586 | 47.8654 | -0.5734 |
| Baseline | Oxidative 1.5 kg/t | 5 | 1.50 | 1.0000 | 0.01513 | 1.51513 | 3.1666 | 51.1414 | +2.7027 |
| Baseline | Table 1 upper rate | 5 | 0.50 | 1.6321 | 0.02470 | 0.52470 | 1.0966 | 48.4657 | +0.0269 |
| Full-Range | Combined base | 5 | 0.50 | 1.0000 | 0.01278 | 0.51278 | 1.0717 | 47.1612 | 0.0000 |
| Full-Range | Residence 2 min | 2 | 0.50 | 1.0000 | 0.00511 | 0.50511 | 1.0557 | 47.1396 | -0.0216 |
| Full-Range | Residence 10 min | 10 | 0.50 | 1.0000 | 0.02556 | 0.52556 | 1.0984 | 47.1972 | +0.0360 |
| Full-Range | Oxidative 0.3 kg/t | 5 | 0.30 | 1.0000 | 0.01278 | 0.31278 | 0.6537 | 46.5876 | -0.5736 |
| Full-Range | Oxidative 1.5 kg/t | 5 | 1.50 | 1.0000 | 0.01278 | 1.51278 | 3.1617 | 49.8645 | +2.7033 |
| Full-Range | Table 1 upper rate | 5 | 0.50 | 1.6321 | 0.02086 | 0.52086 | 1.0886 | 47.1840 | +0.0228 |
| PAS′-SO | Combined base | 5 | 0.50 | 1.0000 | 0.01291 | 0.51291 | 1.0720 | 47.9067 | 0.0000 |
| PAS′-SO | Residence 2 min | 2 | 0.50 | 1.0000 | 0.00516 | 0.50516 | 1.0558 | 47.8849 | -0.0219 |
| PAS′-SO | Residence 10 min | 10 | 0.50 | 1.0000 | 0.02582 | 0.52582 | 1.0990 | 47.9431 | +0.0364 |
| PAS′-SO | Oxidative 0.3 kg/t | 5 | 0.30 | 1.0000 | 0.01291 | 0.31291 | 0.6540 | 47.3331 | -0.5736 |
| PAS′-SO | Oxidative 1.5 kg/t | 5 | 1.50 | 1.0000 | 0.01291 | 1.51291 | 3.1620 | 50.6099 | +2.7032 |
| PAS′-SO | Table 1 upper rate | 5 | 0.50 | 1.6321 | 0.02107 | 0.52107 | 1.0890 | 47.9297 | +0.0230 |

## Mesh and multistart certificates

For Standard the mesh column is the absolute capture-cost shift. For each other mode it is the absolute change in its cost difference from the same-mesh Standard. The acceptance levels are $0.10/t for the paired mesh delta and $0.05/t for the two-start spread. Starts use the least-cost certified phase on each initialization. The raw phase attempts are retained.

| Solvent | Case | 17→33 $/t | 17 starts | 17 spread $/t | 33 starts | 33 spread $/t |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | Standard | 0.00589 | 2 | 0.00000 | 2 | 0.00000 |
| Baseline | Dynamic U | 0.00227 | 2 | 0.00000 | 2 | 0.00000 |
| Baseline | Degradation | 0.00013 | 2 | 0.00000 | 2 | 0.00000 |
| Baseline | Combined | 0.00234 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Standard | 0.00563 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Dynamic U | 0.00052 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Degradation | 0.00008 | 2 | 0.00000 | 2 | 0.00000 |
| Full-Range | Combined | 0.00057 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Standard | 0.00571 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Dynamic U | 0.00206 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Degradation | 0.00010 | 2 | 0.00000 | 2 | 0.00000 |
| PAS′-SO | Combined | 0.00212 | 2 | 0.00000 | 2 | 0.00000 |

24/24 reoptimized mesh-by-mode cases and 12/12 at 33 nodes are certified. The largest scaled primal and KKT defects among these cases are 4.1e-08 and 1.21e-07. The largest relative material and charge defects are 2.32e-15 and 2.99e-14. The largest absolute overall energy defect is 1.72e-05 W. The run records 120 branch attempts with 2.21 h summed serial worker wall time. The coupled column and recycle solves dominate runtime. Same-branch continuation and the use of fixed designs for the loss sensitivity avoid additional geometry searches.

All 120 attempts reached IPOPT's success status. The 48 subcooled attempts reached incipience and lacked a flashing witness at the same design. The accepted flashing candidates support a local comparison across the explored starts. All attempts retain their original status and numerical fields in [attempt_summary.csv](attempt_summary.csv).

The slowest attempt, the independent Baseline Dynamic U subcooled solve at 33 nodes, spent 525 s in IPOPT over 158 iterations. Its flash gap was 4.24 × 10⁻¹¹ at the incipient boundary. The matched subcooled continuation reached the same stationary cost in its bounded attempt. Same-branch warm starts preserve that branch comparison and avoid rebuilding the initial state from the flashing solution.

Slice 2 remains gated on the upstream Amine-Thermodynamics five-component volatile-MEA vapor parameter packet. The Slice 1 cost model prices MEA loss and retains the original recycle component and energy balances.

## Reproduction

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export EPCSAFT_HSL_LIBRARY="<local MA57 shared library>"
scripts=analyses/economic_optimization/scripts/issue136_dynamic_hx_degradation
campaign=.pse-runs/economic_optimization/issue136_dynamic_hx_degradation/campaign
uv run --frozen python "$scripts/run.py" --output "$campaign"
uv run --frozen python "$scripts/summarize.py" "$campaign" "${campaign%/campaign}/retained"
```

Use the clean source commit specified in [provenance.json](provenance.json). The archive contains worker and collector outputs, checkpoints, logs, requests, and branch selection metadata. The condensed comparisons are in [summary.csv](summary.csv) and numerical gates are in [verification.txt](verification.txt).

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
