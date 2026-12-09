# Shahid R2 thermal-pinch diagnosis

## Results

At 298.15 K ambient, the prescribed 15 W/(m²·K) scenario raises dry CO₂ removal from 45.61% to 56.05% against 55.8% measured. It rejects 144.4 W, lowers the liquid peak from 348.2 to 339.3 K, and lowers the maximum liquid-equilibrium to gas CO₂ fugacity ratio from 0.9999 to 0.860. At 300.15 K ambient the same coefficient gives 55.67%. The 6.25 pp six-tap RMSE and +8.62 pp residual at 1.36 m from the gas inlet show that the outlet agreement leaves a substantial interior discrepancy. The sensitivity establishes the thermal mechanism within the retained model. R2 wall duty and axial temperatures remain unmeasured.

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/mdea_shahid_r2/issue127-pre-cleanup/analyses/mdea_shahid_r2/results/runs/issue102_part_a_thermal_pinch/thermal_pinch.png)

### Wall-loss ladder

Both feeds are 303.15 K and lean loading is 0.01 mol CO₂/mol MDEA. The duty, liquid temperatures, maximum ratio, and tap RMSE columns correspond to 298.15 K ambient. The isothermal row gives the cooling limit with the liquid held at its inlet temperature.

| Wall coefficient W/(m²·K) | Dry removal % at 298.15 K ambient | Dry removal % at 300.15 K ambient | Duty W | Peak / outlet liquid K | Max fugacity ratio | Dry tap RMSE pp |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 45.61 | 45.61 | 0.0 | 348.2 / 342.0 | 0.9999 | 8.11 |
| 2.5 | 48.03 | 47.92 | 30.3 | 346.3 / 338.6 | 0.9766 | 7.64 |
| 5 | 50.15 | 49.95 | 57.8 | 344.7 / 335.4 | 0.9523 | 7.24 |
| 10 | 53.58 | 53.26 | 105.5 | 341.9 / 329.5 | 0.9035 | 6.64 |
| 15 | 56.05 | 55.67 | 144.4 | 339.3 / 324.2 | 0.8605 | 6.25 |
| 20 | 57.78 | 57.40 | 175.7 | 337.0 / 319.6 | 0.8288 | 6.01 |
| 30 | 59.85 | 59.52 | 220.5 | 332.9 / 312.4 | 0.8021 | 5.75 |
| 50 | 61.49 | 61.25 | 266.0 | 326.2 / 304.7 | 0.8068 | 5.54 |
| Isothermal | 61.37 | — | 275.6 | 303.15 / 303.15 | 0.7608 | 4.62 |

The isothermal case gives 0.12 pp less removal than the 50 W/(m²·K) case on both meshes. On 69 nodes, the greater bulk fugacity driving force contributes +0.519 mmol/s to the change in integrated uptake, while the lower effective film conductance contributes −0.527 mmol/s. The lower half of the bed gains 0.340 mmol/s and the upper half loses 0.348 mmol/s. The cooling limit therefore gives only a thermal bound. The [decomposition](isothermal_diagnosis.json) uses the solved bulk and interfacial fugacities and includes transfer area in the effective conductance.

### Inlet bounds

Dry removal in percent, at 298.15 K ambient. Temperature changes apply to both feeds at a fixed loading of 0.01 mol/mol. Loading changes hold both feeds at 303.15 K.

| Input | Value | Adiabatic | 5 W/(m²·K) | 15 W/(m²·K) |
|---|---:|---:|---:|---:|
| Both inlets K | 298.15 | 48.32 | 52.14 | 56.95 |
| Both inlets K | 300.15 | 47.24 | 51.36 | 56.60 |
| Both inlets K | 303.15 | 45.61 | 50.15 | 56.05 |
| Both inlets K | 308.15 | 42.89 | 48.06 | 55.02 |
| Lean CO₂ mol/mol | 0.0001 | 46.09 | 50.70 | 56.71 |
| Lean CO₂ mol/mol | 0.001 | 46.04 | 50.65 | 56.65 |
| Lean CO₂ mol/mol | 0.01 | 45.61 | 50.15 | 56.05 |
| Lean CO₂ mol/mol | 0.05 | 43.71 | 47.97 | 53.40 |
| Lean CO₂ mol/mol | 0.10 | 41.36 | 45.27 | 50.17 |

### Kinetic and area sensitivity

Both comparison anchors use 300.15 K for both feeds and ambient with lean loading 0.001 mol/mol. Reference removal is 47.69% adiabatic and 56.86% with cooling. Changes are in pp from the corresponding reference, with tap changes reported as the maximum absolute shift.

| Perturbation | Adiabatic removal Δ | Cooled removal Δ | Adiabatic max tap Δ | Cooled max tap Δ |
|---|---:|---:|---:|---:|
| 0.5× kinetics | -0.025 | -0.210 | 0.921 | 1.086 |
| 2× kinetics | +0.019 | +0.132 | 0.617 | 0.767 |
| 0.75× area | -0.011 | -1.167 | 2.490 | 2.203 |
| 1.25× area | ≈0 | +0.596 | 2.115 | 2.089 |

Cooling increases the outlet response to both perturbations. The area perturbations already shift individual taps by up to 2.49 pp in the adiabatic model. For Part B, both removal and the axial profile can distinguish film closures on a common thermal basis. The present enhancement model still carries the extrapolations in the exploratory basis, including the Camacho kinetics above 313 K.

## Physical basis

R2 is a 40 bar countercurrent run in a 46 mm ID × 2.04 m packed absorber with 3 M MDEA, 5.983 L/h of lean solution, and 1.8 kg/h of mixed gas at 38.5 mol% inlet CO₂ on the assumed dry basis. All cases retain the B1 liquid thermodynamics, CO₂/H₂O/CH₄ vapor, packing, hydraulic, and enhancement-film closures in the [exploratory basis](../issue102_exploratory_r2/basis.md).

Shahid (2019) Fig. 8e showed a mid-bed liquid-temperature peak and lower-bed cooling in **1 M MEA at 50 bar**. The authors discussed both water evaporation and wall heat loss and supplied neither ambient temperature nor wall duty. Shahid (2021) §2.1 describes freshly prepared MDEA feed without quantifying its inlet CO₂ loading. R2 also lacks a measured temperature profile for checking the predicted pinch. The wall coefficient, ambient temperature, inlet temperatures, and lean loading here are prescribed scenario inputs. R2 CO₂ observations enter the gas-feed specification and the comparisons with Table 3. The wall coefficient was chosen independently of those comparisons. [Shahid 2019, Fig. 8e](https://doi.org/10.1021/acs.iecr.9b01482) · [Shahid 2021, §2.1 and Table 3](https://doi.org/10.1016/j.jngse.2021.103829) · [Issue design and review](https://github.com/tannerpolley/MEA-Absorption-Column/issues/102#issuecomment-7360607432)

Take $z=0$ at the gas inlet and $L=2.04$ m at the liquid inlet. The signed rate of heat loss to ambient per unit bed length is $q_w=U_w\pi D_i(T_L-T_{\mathrm{amb}})$, referenced to the inner wall area $\pi D_i\,dz$. With both enthalpy flows positive along their respective flow directions and $q_{\mathrm{int}}$ the interphase heat transfer to the liquid per unit length, $H'_L=-q_{\mathrm{int}}+q_w$ and $H'_V=-q_{\mathrm{int}}$. The wall acts directly on the liquid. The trapezoidal discretization gives the corrected invariant $H_L^{\mathrm{shift}}(z)-H_V^{\mathrm{shift}}(z)-\int_0^z q_w\,dz$. The global heat check includes the same signed duty in the outlet sum. The isothermal limit imposes $T_L(z)=T_{L,\mathrm{in}}$ while retaining the gas energy balance. Its reported duty is the thermostat duty recovered from the liquid balance in each cell.

## Verification

| Check | Observed | Limit |
|---|---:|---:|
| Zero wall 35-node dry removal | 45.61156% | Retained 45.61156% |
| Same-mesh dry removal change | 1.1e-09 pp | 10⁻⁶ pp |
| Same-mesh maximum dry / wet tap change | 1.7e-06 / 1.6e-06 pp | 10⁻⁴ pp each |
| Same-mesh maximum phase-temperature change | 8.6e-06 K | 10⁻⁴ K |
| Cooled 35→69 dry removal change | 0.005 pp | 0.05 pp |
| Cooled 35→69 maximum dry / wet tap change | 0.024 / 0.024 pp | 0.10 pp each |
| Worst energy global / nodal / phase-cell error | 3.2e-07 / 4.4e-07 / 1.1e-07 W | 10⁻⁴ W each |
| Worst CO₂/H₂O global / nodal / phase-cell error | 2.1e-17 / 2.1e-17 / 9.9e-13 mol/s | 10⁻¹² mol/s each |

All 62 solves passed the discrete and balance checks and the native lean-inlet tolerance. Analytical MDEA and methane flows are constant by construction. The Engine final integration check, four contract tests, wall closure unit test, and 86 focused configuration and method tests passed.

## Reproduce and inspect

The run uses the frozen Engine wheel at commit `38fba6d496b64f932c3235359f86fc4ffa7393cf` and SHA-256 `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. Run from the repository root. A fresh output directory preserves the retained attempts.

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=analyses/mdea_shahid_r2/scripts/issue102_part_a_thermal_pinch
replay=.pse-runs/mdea_shahid_r2/issue102_part_a_thermal_pinch/replay
uv run --frozen python "$run/run_thermal.py" --attempts "$replay/attempts"
uv run --frozen python "$run/summarize.py" --attempts "$replay/attempts" --output "$replay"
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
uv run --frozen pytest -q tests/test_epcsaft_contract.py "$run/test_wall_balance.py"
```

[Scenarios](scenarios.csv) contain the complete matrix, including matched inlet/ambient temperatures and asymmetric gas-inlet probes. [Taps](taps.csv) retain both composition bases and each residual. [Attempts](attempts/) retain the inputs, states, nodal diagnostics, signed cell duties, and a per-case log. [Checks](checks.json) retain the same-mesh replay and cooled mesh comparisons. [verification.log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/mdea_shahid_r2/issue127-pre-cleanup/analyses/mdea_shahid_r2/results/runs/issue102_part_a_thermal_pinch/verification.log) and [focused_checks.log](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/mdea_shahid_r2/issue127-pre-cleanup/analyses/mdea_shahid_r2/results/runs/issue102_part_a_thermal_pinch/focused_checks.log) record the Engine and test outputs. The campaign used up to four single-threaded processes with a 120 s solve limit per case. Engine state evaluations in the finite-difference Jacobian dominate the work. Neighboring scenarios seed each other and each 69-node run starts from its 35-node solution.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
