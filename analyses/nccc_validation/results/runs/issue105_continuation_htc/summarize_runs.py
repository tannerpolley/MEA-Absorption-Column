"""Summarize retained Case 7C defects, closures and thermal-wave observables."""
import csv
from pathlib import Path

import numpy as np

from solve import BASELINE, HERE, read, write
from report import crossings, taps
from summarize import metrics

CELLS = ("liquid_CO2", "liquid_H2O", "gas_CO2", "gas_H2O", "liquid_energy", "gas_energy", "pressure")
NODES = ("holdup", "CO2_liquid_film", "CO2_gas_film", "water_gas_film", "interface_energy")
INLETS = ("liquid_CO2", "liquid_H2O", "gas_CO2", "gas_H2O", "liquid_T", "gas_T", "pressure")


def results(path, positions, observed):
    record = read(path)
    result = record["result"]
    info = {key: result.get(key) for key in (
        "status", "accepted", "iterations", "failure", "scaled_residual_inf", "scaled_bound_violation_inf"
    )}
    info.update(runtime_s=record.get("runtime_s"), engine_liquid_linear_solver=record.get("engine_liquid_linear_solver"))
    if not result["profile_finite"]:
        return info
    z, u = np.asarray(result["grid"]), np.asarray(result["profile"])
    shared = metrics(record, positions)
    t_l, t_g = (shared.pop(f"{phase}_tap_k") - 273.15 for phase in ("liquid", "vapor"))
    info.update(shared, peak_liquid_c=shared["peak_liquid_k"] - 273.15,
                peak_liquid_z_m=z[np.argmax(u[4])], peak_tap_z_m=positions[np.argmax(t_l)],
                water_evap_to_condensation_zero_m=crossings(z, -u[9], descending=True),
                water_condensation_to_evap_zero_m=crossings(z, -u[9], descending=False))
    for pos, liquid, vapor, measured in zip(positions, t_l, t_g, observed, strict=True):
        info.update({
            f"liquid_{pos:.1f}m_c": liquid, f"gas_{pos:.1f}m_c": vapor,
            f"liquid_{pos:.1f}m_minus_morgan_k": liquid - measured,
            f"gas_{pos:.1f}m_minus_morgan_k": vapor - measured,
        })
    info["liquid_tap_rmse_k"] = np.sqrt(np.mean((t_l - observed)**2))
    r = np.asarray(record["sources"])
    info["energy_source_mismatch_w_m"] = np.max(abs(r[4] - r[5]))
    d, a, b = (np.asarray(result[key]) for key in ("defects", "algebraic_residual", "boundary_residual"))
    for label, value in zip(CELLS, np.max(abs(d), axis=1), strict=True):
        info[f"max_cell_{label}"] = value
    for label, value in zip(NODES, np.max(abs(a), axis=1), strict=True):
        info[f"max_node_{label}"] = value
    scale = record["scaling"]
    candidates = [
        ("cell", d, np.asarray(scale["balance_scale"])[:, None] * np.diff(z), CELLS),
        ("node", a, np.asarray(scale["algebraic_scale"])[:, None], NODES),
        ("inlet", b.reshape(-1, 1), np.asarray(scale["boundary_scale"])[:, None], INLETS),
    ]
    scores = []
    for group, raw, denom, names in candidates:
        scaled = abs(raw) / denom
        row, col = np.unravel_index(np.argmax(scaled), scaled.shape)
        scores.append((scaled[row, col], group, names[row], col, raw[row, col]))
    _, group, equation, index, raw = max(scores)
    info.update(dominant_group=group, dominant_equation=equation, dominant_index=index,
                dominant_raw_residual=raw)
    fields = record.get("diagnostics", {})
    if "interface_temperature_k" in fields:
        def series(key):
            return np.asarray(fields[key])
        jump = series("interface_temperature_k") - u[4]
        hl = series("liquid_h_w_m2_k")
        amplitude = read(path.parent / "inputs.json")["amplitude"]
        closure = (hl * jump / amplitude - series("gas_sensible_w_m2")
                   - series("water_condensation_w_m2") - series("co2_absorption_w_m2"))
        info.update(
            min_interface_minus_liquid_k=jump.min(),
            max_interface_minus_liquid_k=jump.max(),
            min_liquid_h_w_m2_k=hl.min(), max_liquid_h_w_m2_k=hl.max(),
            min_gas_h_w_m2_k=min(fields["gas_h_w_m2_k"]),
            max_gas_h_w_m2_k=max(fields["gas_h_w_m2_k"]),
            max_interface_balance_w_m2=np.max(abs(closure)),
        )
    return info


def summarize(folder, positions, observed):
    input_path = folder / "inputs.json"
    inputs = read(input_path) if input_path.is_file() else {}
    log = (folder / "solve.log").read_text()
    modes = folder.relative_to(HERE / "attempts").parts
    _, stopped, exit_text = log.rpartition("exit_code=")
    exit_code = int(exit_text.splitlines()[0]) if stopped else None
    attempt = dict(attempt="/".join(modes), mode=inputs.get("mode", modes[0]),
                   amplitude=inputs.get("amplitude"),
                   seed=inputs.get("restart", {}).get("path"),
                   exit_code=exit_code, accepted=False,
                   status="No returned iterate" if stopped else "In progress")
    for name in ("result.json", "recovered_result.json"):
        path = folder / name
        if path.is_file():
            return {**attempt, "result_file": str(path.relative_to(HERE)), **results(path, positions, observed)}
    initial = folder / "initial_defects.json"
    if initial.is_file():
        attempt["initial_scaled_residual_inf"] = read(initial)["scaled_residual_inf"]
    attempt["diagnostic"] = next((line for line in reversed(log.splitlines())
                                  if line and not line.startswith("exit_code=")), None)
    return attempt


def draw(baseline, attempts, positions, observed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    endpoint_names = {
        "aronu_log_pressure": ("#0072B2", "Aronu, log pressure"),
        "aronu_linear_pressure": ("#CC79A7", "Aronu, linear pressure"),
        "pas": ("#D55E00", "Provisional PAS"),
        "htc": ("#009E73", "Finite liquid heat resistance"),
    }
    fig, (ax_t, ax_w) = plt.subplots(2, 1, figsize=(7, 5.8), sharex=True, layout="constrained")
    plotted = set()
    for row in [baseline, *attempts]:
        if not row["accepted"] or (row["amplitude"] != 1. and row["mode"] != "fit_a"):
            continue
        mode = row["mode"]
        if mode in plotted:
            continue
        plotted.add(mode)
        result = read(HERE / row["result_file"])["result"]
        z, u = np.asarray(result["grid"]), np.asarray(result["profile"])
        color, label = endpoint_names.get(mode, ("#444444", "Fit A"))
        style = "--" if mode == "fit_a" else "-"
        ax_t.plot(z, u[4] - 273.15, style, color=color, label=label)
        ax_w.plot(z, u[9], style, color=color)
    ax_t.scatter(positions, observed, facecolors="white", edgecolors="black", label="Morgan Table C2", zorder=6)
    ax_t.legend(frameon=False, ncols=2, fontsize=8)
    ax_t.set_ylabel("Liquid temperature (°C)")
    ax_w.axhline(0., color="#888888", linewidth=.7)
    ax_w.set_ylabel("Water flux (mol m⁻² s⁻¹)")
    ax_w.set_xlabel("Height above gas inlet (m)")
    ax_w.set_xlim(0., 6.)
    for ax in (ax_t, ax_w):
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "profiles.png", dpi=160)


def main():
    positions, observed = taps()
    baseline = dict(attempt="fit_a_hot", mode="fit_a", amplitude=0., result_file=str(Path("..") / BASELINE.relative_to(HERE.parent)))
    baseline.update(results(BASELINE, positions, observed))
    attempts = [summarize(path.parent, positions, observed) for path in sorted((HERE / "attempts").rglob("solve.log"))]
    rows = [baseline, *attempts]
    write(HERE / "summary.json", dict(tap_z_m=positions, morgan_table_c2_c=observed, attempts=rows))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(baseline, attempts, positions, observed)


if __name__ == "__main__":
    main()
