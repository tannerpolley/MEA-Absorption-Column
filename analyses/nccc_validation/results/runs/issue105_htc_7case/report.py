"""Collect every endpoint, pool the 35 matched tap errors and render measured/profile comparisons."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inputs import HERE, archive, write
from solve import AREA_FRACTION, label


def profile_metrics(folder, row):
    """Resolved conductivity domain and signed errors on a common tap basis."""
    with np.load(folder/"profile.npz") as data:
        grid, state = data["grid"], data["state"]
    if row["arm"] == "baseline":
        receipt, reference = archive(row["case"], "species")
        np.testing.assert_array_equal(grid, reference["native_profile"]["grid"])
        row["isothermal_reference_sha256"] = receipt["numerical_record_sha256"]
        row["isothermal_max_state_change"] = float(np.max(np.abs(state - reference["native_profile"]["state_matrix"])))
    request = json.loads((folder/"input.json").read_text())["request"]
    case = json.loads(Path(request["case"]["physical_input_file"]).read_text())
    inlet = case["physical_inputs"]["liquid_feed_mol_s"]
    mw = case["liquid_molar_masses_kg_mol"]
    # Both liquid reduced states are apparent CO2 and water flows.
    alpha = state[0] / inlet[1]
    solvent_w = inlet[1]*mw[1] / (inlet[1]*mw[1] + state[1]*mw[2])
    for key, v in (("liquid_c",state[4]-273.15), ("loading",alpha), ("mea_mass_fraction",solvent_w)):
        row[f"{key}_min"], row[f"{key}_max"] = float(v.min()), float(v.max())
    row["nodes_above_50c"] = int(np.count_nonzero(state[4] > 323.15))
    row["nodes_above_037_loading"] = int(np.count_nonzero(alpha > .37))
    for phase in ("liquid", "gas"):
        row[f"{phase}_tap_errors_k"] = (np.asarray(row[f"{phase}_tap_c"]) - row["observed_tap_c"]).tolist()
    if (folder/"heat.npz").exists() and row["water_zero_m"]:
        z0 = row["water_zero_m"][-1]
        with np.load(folder/"heat.npz") as heat:
            z = np.r_[z0,grid[grid > z0]]
            area = heat["area_per_length_m"] * AREA_FRACTION.get(row["arm"], 1.)
            for key in ("water_latent_w_m2", "co2_latent_w_m2"):
                rate = area*heat[key]
                row[key.replace("_w_m2", "_above_water_zero_kw")] = np.trapezoid(np.interp(z,grid,rate),z)/1000


def main():
    attempts = []
    for folder in sorted((HERE/"attempts").iterdir()):
        path = folder/"result.json"
        row = json.loads(path.read_text()) if path.exists() else {"accepted":False, "status":"No returned endpoint"}
        row["label"] = folder.name
        row["log"] = str((folder/"solver.log").relative_to(HERE))
        if "liquid_tap_c" in row and (folder/"profile.npz").exists():
            profile_metrics(folder, row)
        attempts.append(row)
    sweep = {}
    fig, axes = plt.subplots(2,4, figsize=(12,6.5), sharex=True, sharey=True, layout="constrained")
    for i in range(1,8):
        case = f"{i}C"
        n = 33 if i <= 5 else 65
        ax = axes.flat[i-1]
        for arm, color, linestyle in (("baseline","#667584","--"), ("finite","#007b79","-")):
            lab = label(case,n,"species",arm)
            row = next((r for r in attempts if r["label"]==lab), None)
            if row is None or not row.get("accepted") or "liquid_tap_c" not in row:
                continue
            sweep.setdefault(arm, []).append(row)
            data = np.load(HERE/"attempts"/lab/"profile.npz")
            ax.plot(data["grid"], data["state"][4]-273.15, linestyle, color=color,
                    label={"baseline":"Isothermal interface","finite":"Finite liquid resistance"}[arm])
            if arm=="finite":
                ax.scatter(row["tap_positions_m"],row["observed_tap_c"],marker="o",s=24,facecolor="white",
                           edgecolor="#252525",zorder=4,label="Morgan Table C2")
        ax.set_title(case, loc="left", weight="bold")
        ax.set_xticks([0,2,4,6])
        ax.grid(axis="y", color=".88", lw=.6)
        ax.spines[["right","top"]].set_visible(False)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels,loc="center left",frameon=False)
    fig.supxlabel("Height above gas inlet (m)")
    fig.supylabel("Bulk-liquid temperature (°C)")
    fig.savefig(HERE/"profiles.png",dpi=180)
    plt.close(fig)

    aggregate = {}
    for arm, rows in sweep.items():
        aggregate[arm] = dict(cases=len(rows), taps=sum(len(r["observed_tap_c"]) for r in rows),
                              capture_mae_pp=np.mean([abs(r["capture_error_pp"]) for r in rows]))
        for phase in ("liquid","gas"):
            errors = np.concatenate([np.array(r[f"{phase}_tap_c"]) - r["observed_tap_c"] for r in rows])
            aggregate[arm][f"{phase}_rmse_k"] = np.sqrt(np.mean(errors**2))
    write(HERE/"summary.json",dict(aggregate=aggregate, attempts=attempts))
    with (HERE/"tap_errors.csv").open("w") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["label","accepted","z_m","measured_c","liquid_c","gas_c","liquid_error_k","gas_error_k"])
        for row in attempts:
            if "liquid_tap_errors_k" in row:
                for tap in zip(*(row[k] for k in ("tap_positions_m","observed_tap_c","liquid_tap_c","gas_tap_c","liquid_tap_errors_k","gas_tap_errors_k")), strict=True):
                    writer.writerow([row["label"],row["accepted"],*tap])

    with (HERE/"summary.csv").open("w") as dst:
        scalar_keys = dict.fromkeys(k for row in attempts for k,v in row.items() if not isinstance(v,(dict,list)))
        writer = csv.DictWriter(dst,fieldnames=[*scalar_keys,"water_zero_m","tap_3p6_bias_k"],extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        for row in attempts:
            vals = dict(row)
            if "liquid_tap_c" in row:
                vals["tap_3p6_bias_k"] = row["liquid_tap_c"][3]-row["observed_tap_c"][3]
                vals["water_zero_m"] = " ".join(f"{z:.8g}" for z in row["water_zero_m"])
            writer.writerow(vals)
    print(json.dumps(aggregate,indent=2))
    if any(aggregate.get(arm, {}).get("taps") != 35 for arm in ("baseline","finite")):
        raise SystemExit("Incomplete matched seven-case comparison; retained all individual outcomes")
    for row in attempts:
        if not row["accepted"]:
            raise SystemExit(f"Check failed for {row['label']}; retained in summary")
        if row.get("isothermal_max_state_change",0.) > 1e-11:
            raise SystemExit(f"Isothermal invariance failed for {row['label']}")



if __name__ == "__main__":
    main()
