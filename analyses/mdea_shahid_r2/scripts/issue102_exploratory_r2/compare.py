"""Generate the R2 comparison and profile figure from retained attempts."""
import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from run_r2 import CASES, OUTPUT as HERE, LENGTH, figure_data, make_phases, read, write


def load(label):
    return read(HERE / "attempts" / f"{label}.json")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tap_data(attempt, depth_m, basis):
    z = np.asarray(attempt["z_from_gas_inlet_m"])
    indices = [int(np.argmin(abs(z - (LENGTH - depth)))) for depth in depth_m]
    if not np.allclose(z[indices], LENGTH - depth_m):
        raise ValueError("Each measurement coordinate must be a retained model node")
    return np.array([attempt["nodes"][i][f"{basis}_co2"] for i in indices])


def removal(profile):
    return 100 * (1-profile[0]/profile[-1])


def diagnostics(attempt, reference):
    states = np.array(attempt["states"])
    nodes = attempt["nodes"]
    inlet, outlet = states[0], states[-1]
    a_feed = attempt["lean_feed_mol_s"][2]
    v_feed_co2 = attempt["gas_feed_mol_s"][0]
    area = [n["area_m2_m3"] for n in nodes]
    loading = states[:, 0]/a_feed
    ratios = np.array([n["liquid_co2_fugacity_pa"]/n["gas_co2_fugacity_pa"] for n in nodes])
    row = dict(case=attempt["case"], status=attempt["status"],
               liquid_inlet_k=attempt["inputs"]["liquid_t"], gas_inlet_k=attempt["inputs"]["gas_t"],
               lean_loading=attempt["inputs"]["loading"], kinetics_multiplier=attempt["inputs"]["kinetics_multiplier"],
               area_multiplier=attempt["inputs"]["area_multiplier"],
               gas_outlet_co2_mol_pct_dry=100*nodes[-1]["dry_co2"],
               mole_fraction_removal_pct_dry=removal([nodes[-1]["dry_co2"], nodes[0]["dry_co2"]]),
               molar_flow_removal_pct=100*(inlet[2]-outlet[2])/v_feed_co2,
               profile_rmse_pp=100*np.sqrt(np.mean((tap_data(attempt, figure_data()[0], "dry")[:-1]-reference[:-1])**2)),
               liquid_max_k=max(states[:, 4]), rich_loading=loading[0],
               effective_area_min_m2_m3=min(area), effective_area_max_m2_m3=max(area),
               max_scaled_discrete_residual=attempt["scaled_residual_max"],
               elapsed_s=attempt["elapsed_s"])
    return row, ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thermal-probe", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Read the replay labels in the README")
    args = parser.parse_args()
    depth, reference = figure_data()
    prefix = "replay" if args.replay else "baseline"
    grid_cases = [load(f"{prefix}_mesh{i}") for i in (1, 2, 4)]
    base = grid_cases[-1]
    sensitivity_labels = [f"replay_{name}" if args.replay else f"{name}_mesh2"
                          for name in CASES if name != "baseline"]
    cases = [base, *(load(label) for label in sensitivity_labels)]
    if any(case["status"] != "converged" for case in cases + grid_cases):
        raise RuntimeError("A preselected case missed the numerical gate. Inspect its retained attempt.")

    predictions = np.array([100*tap_data(case, depth, "dry") for case in cases])
    dry, wet = predictions[0], 100*tap_data(base, depth, "wet")
    table = [
        dict(depth_from_gas_outlet_m=float(z), shahid_mol_pct=float(100*y),
             model_mol_pct_dry=float(model), model_mol_pct_wet=float(w),
             model_error_pp=float(model-100*y), oat_min_mol_pct=float(lo),
             oat_max_mol_pct=float(hi), inlet_boundary=i == len(depth)-1)
        for i, (z, y, model, w, lo, hi) in enumerate(
            zip(depth, reference, dry, wet, predictions.min(axis=0), predictions.max(axis=0), strict=True))
    ]
    sensitivity = [diagnostics(case, reference)[0] for case in cases]
    write_csv(HERE / "profile.csv", table)
    write_csv(HERE / "sensitivity.csv", sensitivity)

    grid_checks = []
    for coarse, fine in zip(grid_cases[:-1], grid_cases[1:], strict=True):
        coarse_y, fine_y = (tap_data(case, depth, "dry") for case in (coarse, fine))
        grid_checks.append(dict(
            coarse_nodes=len(coarse["nodes"]), fine_nodes=len(fine["nodes"]),
            maximum_tap_change_pp=100*max(abs(coarse_y-fine_y)),
            removal_change_pp=abs(removal(coarse_y)-removal(fine_y)),
        ))

    _, ratios = diagnostics(base, reference)
    z = np.asarray(base["z_from_gas_inlet_m"])
    pinch_idx = int(np.argmin(abs(z - 0.68)))
    state = base["states"][pinch_idx]
    pinch = dict(depth_from_gas_outlet_m=LENGTH-z[pinch_idx],
                 liquid_temperature_k=state[4],
                 fugacity_ratio_liquid_over_gas=ratios[pinch_idx],
                 liquid_co2_fugacity_pa=base["nodes"][pinch_idx]["liquid_co2_fugacity_pa"],
                 gas_co2_fugacity_pa=base["nodes"][pinch_idx]["gas_co2_fugacity_pa"],
                 local_co2_flux_mol_m2_s=base["nodes"][pinch_idx]["co2_flux"],
                 peak_co2_flux_mol_m2_s=max(n["co2_flux"] for n in base["nodes"]))
    if args.thermal_probe:
        liquid, _ = make_phases()
        i_f = liquid.output_index["fugacity:carbon-dioxide"]
        # One fixed-composition call, with no column result inferred from it.
        inputs = [base["inputs"]["liquid_t"], state[6], state[0], state[1], base["lean_feed_mol_s"][2]]
        pinch["fixed_composition_fugacity_at_lean_inlet_t_pa"] = float(liquid(inputs)[i_f])

    out = dict(
        profile=table, sensitivity=sensitivity, refinement=grid_checks, pinch=pinch,
        removal=dict(shahid_published_pct=55.8, shahid_recomputed_pct=removal(reference),
                     baseline_model_dry_pct=removal(dry), baseline_model_wet_pct=removal(wet),
                     oat_min_pct=min(r["mole_fraction_removal_pct_dry"] for r in sensitivity),
                     oat_max_pct=max(r["mole_fraction_removal_pct_dry"] for r in sensitivity)),
        solver_checks=dict(
            baseline_component_conservation=base["conservation"],
            baseline_max_native_component_error_mol_s=max(
                max(abs(np.asarray(n["component_error_mol_s"]))) for n in base["nodes"]),
            baseline_max_native_charge_error_mol_s=max(abs(n["charge_error_mol_s"]) for n in base["nodes"]),
            baseline_max_film_flux_error_mol_m2_s=max(abs(n["interface_flux_error"]) for n in base["nodes"]),
            baseline_pressure_drop_pa=base["states"][0][6]-base["states"][-1][6],
            all_cases_native_lean_inlet_tolerance_met=all(c["liquid_native_inlet_tolerance_met"] for c in cases),
        ),
    )
    write(HERE / "comparison.json", out)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    plotted_depth = LENGTH-z[::-1]
    curves = np.array([
        100*np.interp(z, case["z_from_gas_inlet_m"], [n["dry_co2"] for n in case["nodes"]])[::-1]
        for case in cases
    ])
    ax.fill_between(plotted_depth, curves.min(axis=0), curves.max(axis=0), color="#cde3ec",
                    label="One-at-a-time sensitivity range")
    ax.plot(plotted_depth, curves[0],
            color="#15536e", lw=2.1, label="Exploratory model")
    ax.scatter(depth[:-1], 100*reference[:-1], c="#9d3721", marker="o", s=30, zorder=4,
               label="Shahid et al. Table 3")
    ax.scatter(depth[-1], 100*reference[-1], edgecolors="#9d3721", facecolors="none", marker="s",
               s=37, zorder=4, label="Reported inlet used as feed")
    ax.set(xlabel="Depth from gas outlet (m)", ylabel="Gas CO₂ (mol %)",
           xlim=(-0.05, 2.09), ylim=(15, 40.5), xticks=depth)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(HERE / "profile.png", dpi=180)


if __name__ == "__main__":
    main()
