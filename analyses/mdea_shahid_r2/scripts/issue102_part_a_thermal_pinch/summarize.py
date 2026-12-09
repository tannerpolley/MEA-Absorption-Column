"""Recompute Part A comparisons and plots from retained nodal results."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_thermal import OUTPUT, RETAINED, LADDER, matrix, r2, trapezoids

from compare import removal, tap_data, write_csv


def row(attempt):
    depth, measured = r2.figure_data()
    dry, wet = (tap_data(attempt, depth, basis) for basis in ("dry", "wet"))
    z = np.array(attempt["z_from_gas_inlet_m"])
    states = np.array(attempt["states"])
    nodes = attempt["nodes"]
    ratios = np.array([n["liquid_co2_fugacity_pa"] / n["gas_co2_fugacity_pa"] for n in nodes])
    archived_pinch_idx = np.argmin(abs(z - 0.68))
    checks = attempt["conservation"]
    return dict(
        case=attempt["case"], status=attempt["status"], axial_nodes=len(z), **attempt["inputs"],
        dry_removal_pct=removal(dry), wet_removal_pct=removal(wet),
        molar_flow_removal_pct=100 * (1 - states[-1, 2] / states[0, 2]),
        gap_to_published_removal_pp=removal(dry) - 55.8,
        dry_tap_rmse_pp=100 * np.sqrt(np.mean((dry[:-1] - measured[:-1])**2)),
        wet_tap_rmse_pp=100 * np.sqrt(np.mean((wet[:-1] - measured[:-1])**2)),
        max_fugacity_ratio=max(ratios), max_fugacity_ratio_z_m=z[np.argmax(ratios)],
        fugacity_ratio_at_z_0_68_m=ratios[archived_pinch_idx],
        max_liquid_k=max(states[:, 4]), max_liquid_z_m=z[np.argmax(states[:, 4])],
        outlet_liquid_k=states[0, 4], rich_loading=states[0, 0]/attempt["lean_feed_mol_s"][2],
        wall_duty_w=checks["cumulative_wall_duty_w"][-1],
        energy_global_w=checks["energy_global_w"], energy_nodal_span_w=checks["energy_nodal_span_w"],
        energy_phase_cell_max_w=max(checks["energy_phase_cell_max_w"]),
        molar_global_mol_s=max(checks["molar_global_mol_s"]),
        molar_nodal_span_mol_s=max(checks["molar_nodal_span_mol_s"]),
        molar_phase_cell_max_mol_s=max(checks["molar_phase_cell_max_mol_s"]),
        native_component_max_mol_s=np.max(abs(np.array([n["component_error_mol_s"] for n in nodes]))),
        native_charge_max_mol_s=max(abs(n["charge_error_mol_s"]) for n in nodes),
        film_flux_match_max_mol_m2_s=max(abs(n["interface_flux_error"]) for n in nodes),
        balance_passed=checks["passed"], native_inlet_passed=attempt.get("liquid_native_inlet_tolerance_met"),
        linear_solver=attempt.get("liquid_linear_solver"), elapsed_s=attempt["elapsed_s"],
        scaled_residual_max=attempt["scaled_residual_max"],
        liquid_native_solves=attempt["liquid_native_solves"], vapor_native_solves=attempt["vapor_native_solves"],
    )


def comparisons(attempts):
    depth, _ = r2.figure_data()
    replay = attempts["zero_wall"]
    reference = r2.read(RETAINED)
    coarse, fine = (attempts[label] for label in ("sensitivity_wall_15", "sensitivity_wall_15_mesh69"))

    def differences(left, right):
        signals = [(tap_data(left, depth, basis), tap_data(right, depth, basis)) for basis in ("dry", "wet")]
        return dict(removal_pp=abs(removal(signals[0][0]) - removal(signals[0][1])),
                    dry_taps_pp=100 * np.max(abs(signals[0][0] - signals[0][1])),
                    wet_taps_pp=100 * np.max(abs(signals[1][0] - signals[1][1])))

    zero = differences(replay, reference)
    zero["temperature_k"] = np.max(abs(np.asarray(replay["states"])[:, 4:6]
                                        - np.asarray(reference["states"])[:, 4:6]))
    zero_tol = dict(removal_pp=1e-6, dry_taps_pp=1e-4, wet_taps_pp=1e-4, temperature_k=1e-4)
    mesh = differences(coarse, fine)
    mesh_tol = dict(removal_pp=0.05, dry_taps_pp=0.1, wet_taps_pp=0.1)
    return dict(zero_wall=dict(
        difference=zero, tolerance=zero_tol, passed=all(zero[k] <= v for k, v in zero_tol.items()),
        retained_dry_removal_pct=removal(tap_data(reference, depth, "dry")),
        replay_dry_removal_pct=removal(tap_data(replay, depth, "dry")),
    ), cooled_35_to_69=dict(difference=mesh, tolerance=mesh_tol,
                           passed=all(mesh[k] <= v for k, v in mesh_tol.items())))


def isothermal_diagnosis(attempts, rows):
    """Decompose the difference in transfer on the already solved profiles."""
    def transport(label):
        keys = ("gas_co2_fugacity_pa", "liquid_co2_fugacity_pa", "interface_co2_fugacity_pa",
                "co2_flux", "area_m2_m3")
        gas, liquid, interface, flux, area = [
            np.array([node[key] for node in attempts[label]["nodes"]]) for key in keys]
        driving = gas - liquid
        rate = flux * area * r2.AREA
        return driving, rate / driving, rate, (interface - liquid) / driving

    comparisons = {}
    for suffix in ("", "_mesh69"):
        finite, fixed = (case + suffix for case in ("wall_50_amb_298.15", "isothermal"))
        z = np.asarray(attempts[finite]["z_from_gas_inlet_m"])
        df_w, k_w, rate_w, liquid_share_w = transport(finite)
        df_i, k_i, rate_i, liquid_share_i = transport(fixed)
        driving_term = trapezoids(z, (k_i + k_w) / 2 * (df_i - df_w))
        conductance_term = trapezoids(z, (df_i + df_w) / 2 * (k_i - k_w))
        rate_difference = trapezoids(z, rate_i - rate_w)
        bottom = z[1:] <= r2.LENGTH / 2
        comparisons[f"{len(z)}_nodes"] = dict(
            dry_removal_change_pp=rows[fixed]["dry_removal_pct"] - rows[finite]["dry_removal_pct"],
            driving_force_term_mol_s=driving_term.sum(),
            effective_conductance_term_mol_s=conductance_term.sum(),
            net_uptake_change_mol_s=rate_difference.sum(),
            lower_half_uptake_change_mol_s=rate_difference[bottom].sum(),
            upper_half_uptake_change_mol_s=rate_difference[~bottom].sum(),
            flux_weighted_liquid_resistance_fraction_wall=(
                trapezoids(z, liquid_share_w * rate_w).sum() / trapezoids(z, rate_w).sum()),
            flux_weighted_liquid_resistance_fraction_isothermal=(
                trapezoids(z, liquid_share_i * rate_i).sum() / trapezoids(z, rate_i).sum()),
        )
    return comparisons


def plot(attempts, rows, output):
    palette = ["#2F3D4F", "#0072B2", "#D55E00", "#009E73"]
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 6.7), layout="constrained")
    for ambient, color, marker in zip((298.15, 300.15), palette[1:3], ("o", "s"), strict=True):
        wall = (0, *LADDER)
        dry = [rows["zero_wall"]["dry_removal_pct"]] + [
            rows[f"wall_{value:g}_amb_{ambient:g}"]["dry_removal_pct"] for value in LADDER]
        ax[0, 0].scatter(wall, dry, c=color, marker=marker, s=32,
                         label=f"Ambient {ambient:.2f} K")
    ax[0, 0].axhline(55.8, color="black", linestyle=":", label="R2 removal")
    ax[0, 0].set(xlabel="Wall coefficient (W m⁻² K⁻¹)", ylabel="Dry CO₂ removal (%)")
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    curves = [
        ("zero_wall", "Adiabatic", "-"),
        ("wall_15_amb_298.15", "15 W m⁻² K⁻¹", "--"),
        ("wall_50_amb_298.15", "50 W m⁻² K⁻¹", "-."),
        ("isothermal", "Isothermal", ":"),
    ]
    for (label, name, style), color in zip(curves, palette, strict=True):
        attempt = attempts[label]
        z = np.array(attempt["z_from_gas_inlet_m"])
        tl = np.array(attempt["states"])[:, 4]
        nodes = attempt["nodes"]
        ratio = [n["liquid_co2_fugacity_pa"]/n["gas_co2_fugacity_pa"] for n in nodes]
        co2 = [100*n["dry_co2"] for n in nodes]
        for panel, profile in zip((ax[0, 1], ax[1, 0], ax[1, 1]), (tl, ratio, co2), strict=True):
            panel.plot(z, profile, label=name, color=color, linestyle=style, linewidth=1.8)
    depth, observed = r2.figure_data()
    ax[0, 1].legend(frameon=False, fontsize=8)
    ax[0, 1].set_ylabel("Liquid temperature (K)")
    ax[1, 0].set(ylabel=r"$f^*_{L,\mathrm{CO_2}}/f_{V,\mathrm{CO_2}}$", ylim=(0, 1.05))
    measurements = ax[1, 1].scatter(r2.LENGTH - depth, 100*observed, c="black", s=24,
                                    marker="x", label="R2 Table 3", zorder=6)
    ax[1, 1].legend(handles=[measurements], frameon=False, fontsize=8)
    ax[1, 1].set_ylabel("Dry gas CO₂ (mol %)")
    for panel in (ax[0, 1], ax[1, 0], ax[1, 1]):
        panel.set(xlabel="Height from gas inlet (m)", xlim=(0, r2.LENGTH))
    for panel in ax.flat:
        panel.grid(alpha=0.20)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "thermal_pinch.png", dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, default=OUTPUT / "attempts")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    attempts = {label: r2.read(args.attempts / f"{label}.json") for label in matrix()}
    for label, attempt in attempts.items():
        if attempt["status"] != "passed" or not attempt["liquid_native_inlet_tolerance_met"]:
            raise ValueError(f"{label} did not pass. Its result and log are in {args.attempts}.")
    rows = {label: row(attempt) for label, attempt in attempts.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scenarios.csv", list(rows.values()))
    depth, observed = r2.figure_data()
    taps = []
    for label, attempt in attempts.items():
        dry, wet = (100 * tap_data(attempt, depth, basis) for basis in ("dry", "wet"))
        taps.extend(dict(case=label, height_from_gas_inlet_m=r2.LENGTH - x, measured_mol_pct=100*y,
                         model_dry_mol_pct=d, model_wet_mol_pct=w,
                         dry_error_pp=d-100*y, wet_error_pp=w-100*y, is_inlet=i == len(depth)-1)
                    for i, (x, y, d, w) in enumerate(zip(depth, observed, dry, wet, strict=True)))
    write_csv(args.output / "taps.csv", taps)
    checks = comparisons(attempts)
    r2.write(args.output / "checks.json", checks)
    r2.write(args.output / "isothermal_diagnosis.json", isothermal_diagnosis(attempts, rows))
    plot(attempts, rows, args.output)
    if not all(check["passed"] for check in checks.values()):
        raise SystemExit("See the missed regression or mesh comparison in checks.json.")


if __name__ == "__main__":
    main()
