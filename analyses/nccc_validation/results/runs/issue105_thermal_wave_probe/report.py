"""Summarize all retained Case 7C attempts and plot the accepted profiles."""
import argparse
import csv
from pathlib import Path

import numpy as np

from run import OUTPUT, _case_frame, _conserved_state_bounds, _resolved_inputs, build_probe, read, resolve_column_config, sample, write
from summarize import metrics as energy_metrics
from budgets import TAPS

BALANCES = ("liquid_co2_mol_s", "liquid_water_mol_s", "gas_co2_mol_s",
            "gas_water_mol_s", "liquid_energy_w", "gas_energy_w", "pressure_pa")
ALGEBRAIC = ("holdup", "co2_liquid_film", "co2_gas_film", "water_gas_film", "interface_energy")


def crossings(x, y, descending):
    segment = (y[:-1] > 0) & (y[1:] <= 0) if descending else (y[:-1] < 0) & (y[1:] >= 0)
    return [float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
            for i in np.flatnonzero(segment)]


def taps():
    with open(TAPS, newline="") as stream:
        table = next(row for row in csv.DictReader(stream) if row["case_id"] == "7C")
    return 6. - 6. * np.array([float(key.split("_")[1]) for key in list(table)[1:]][::-1]), np.array(
        [float(value) for value in list(table.values())[1:]][::-1])


def recover(folder):
    """Evaluate original residuals for a process-timeout iterate without another solve."""
    inputs = read(folder / "inputs.json")
    stop = read(folder / "iterate.json")
    config = resolve_column_config(inputs["request"])
    frame, _ = _case_frame(config)
    resolved = _resolved_inputs(config, frame)
    assembly, driving, _, _ = build_probe(
        config, resolved, inputs["source"], inputs["amplitude"], inputs.get("pressure_basis", "log_pressure"),
        inputs.get("water_volatility_factor", 1.))
    z, profile = assembly["coordinate"], np.asarray(stop["profile"])
    scale = read(OUTPUT / "attempts/fit_a_hot/result.json")["scaling"]
    states = [assembly["node"](position, state) for position, state in zip(z, profile.T, strict=True)]
    conserved, source, alg = (np.column_stack([np.asarray(value[i]).ravel() for value in states]) for i in range(3))
    dx = np.diff(z)
    defect = np.diff(conserved, axis=1) - .5 * dx * (source[:, 1:] + source[:, :-1])
    boundary = np.asarray(assembly["boundary"](profile[:, 0], profile[:, -1])).ravel()
    scaled = max(np.max(np.abs(values) / denom) for values, denom in (
        (defect, np.asarray(scale["balance_scale"])[:, None] * dx),
        (alg, np.asarray(scale["algebraic_scale"])[:, None]),
        (boundary, scale["boundary_scale"]),
    ))
    np.testing.assert_allclose(scaled, stop["scaled_residual_inf"], rtol=1e-6, atol=1e-8)
    lower, upper = _conserved_state_bounds(inputs["scaling_policy"])
    violation = np.maximum(np.maximum(lower[:, None] - profile, profile - upper[:, None]), 0.)
    liquid = assembly["liquid"]._accepted
    write(folder / "recovered_result.json", dict(
        result=dict(status="Process timeout, last IPOPT callback iterate", accepted=False, profile_finite=True,
                    scaled_residual_inf=scaled, iterations=None, defects=defect, algebraic_residual=alg,
                    boundary_residual=boundary, scaled_bound_violation_inf=np.max(violation / np.asarray(scale["state_scale"])[:, None]),
                    grid=z, profile=profile),
        conserved=conserved, sources=source, scaling=scale, driving=sample(driving, profile),
        engine_liquid_linear_solver=getattr(liquid[1], "linear_solver", None) if liquid else None,
    ))


def summarize(folder, positions, measured):
    paths = [folder / name for name in ("result.json", "recovered_result.json")]
    input_path = folder / "inputs.json"
    inputs = read(input_path) if input_path.is_file() else {}
    log = (folder.parent / (folder.name + ".log")).read_text()
    exit_code = int(log.rsplit("exit_code=", 1)[1].splitlines()[0]) if "exit_code=" in log else None
    record_path = next((path for path in paths if path.is_file()), None)
    info = {"attempt": folder.name, "source": inputs.get("source"), "seed": inputs.get("seed"),
            "pressure_basis": inputs.get("pressure_basis", "log_pressure"), "amplitude": inputs.get("amplitude"),
            "water_volatility_factor": inputs.get("water_volatility_factor", 1.), "exit_code": exit_code,
            "status": "No column iterate", "accepted": False}
    if record_path is None:
        info["last_log_diagnostic"] = next((line for line in reversed(log.splitlines())
                                              if line and not line.startswith("exit_code=")), None)
        return info

    record = read(record_path)
    result = record["result"]
    info.update(status=result["status"], accepted=result["accepted"], iterations=result["iterations"],
                scaled_residual_inf=result["scaled_residual_inf"], engine_liquid_linear_solver=record["engine_liquid_linear_solver"],
                runtime_s=record.get("runtime_s"), scaled_bound_violation_inf=result["scaled_bound_violation_inf"])
    profile = np.asarray(result["profile"])
    z = np.asarray(result["grid"])
    shared = energy_metrics(record, positions)
    liquid_taps = shared.pop("liquid_tap_k") - 273.15
    vapor_taps = shared.pop("vapor_tap_k") - 273.15
    info.update(shared)
    for pos, model, gas, ref in zip(positions, liquid_taps, vapor_taps, measured, strict=True):
        info.update({f"liquid_{pos:.1f}m_C": model, f"gas_{pos:.1f}m_C": gas,
                     f"liquid_{pos:.1f}m_error_K": model-ref, f"gas_{pos:.1f}m_error_K": gas-ref})
    uptake = profile[2, 0] - profile[2]
    half = crossings(z, uptake - uptake[-1] / 2, descending=uptake[-1] < 0)
    water_zero = crossings(z, -profile[9], descending=True)
    info.update(co2_half_net_uptake_m=half[0] if half else None,
                water_evap_to_condensation_zero_m=water_zero,
                peak_liquid_c=info.pop("peak_liquid_k") - 273.15,
                peak_liquid_z_m=z[np.argmax(profile[4])],
                peak_liquid_tap_z_m=positions[np.argmax(liquid_taps)],
                mea_terminal_defect_mol_s=0., inert_terminal_defect_mol_s=0.)
    driving = record["driving"]
    minimum = np.asarray(driving["vapor_f_co2_pa"]) - np.asarray(driving["fit_a_bulk_f_co2_pa"]) - driving["applied_offset_pa"]
    info.update(min_applied_bulk_co2_gap_pa=min(minimum), minimum_gap_z_m=z[np.argmin(minimum)])
    raw_defects = np.asarray(result["defects"])
    info.update({f"max_cell_{label}": v for label, v in zip(BALANCES, np.max(abs(raw_defects), axis=1), strict=True)})
    scale = record["scaling"]
    fields = [
        ("cell", raw_defects, np.diff(z) * np.asarray(scale["balance_scale"])[:, None], BALANCES),
        ("node", np.asarray(result["algebraic_residual"]), np.asarray(scale["algebraic_scale"])[:, None], ALGEBRAIC),
        ("inlet", np.asarray(result["boundary_residual"]).reshape(-1, 1), np.asarray(scale["boundary_scale"])[:, None], range(7)),
    ]
    dominant = []
    for group, raw, denominator, labels in fields:
        scores = abs(raw) / denominator
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        dominant.append((scores[row, col], group, str(labels[row]), int(col), float(raw[row, col])))
    _, group, equation, index, raw = max(dominant)
    info.update(dominant_group=group, dominant_equation=equation, dominant_index=index, dominant_raw_residual=raw)
    if not result["accepted"]:
        info["last_log_diagnostic"] = "Wall limit" if exit_code == 124 or result["status"] == "User_Requested_Stop" else result.get("failure")
    return info


def plot(attempts, positions, measured, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"fit_a": ("#0072B2", "-", "Fit A"),
              "aronu": ("#D55E00", "--", "Aronu"),
              "jou": ("#009E73", "-.", "Jou")}
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True, layout="constrained")
    for info in attempts:
        name = info["attempt"]
        if name not in ("fit_a_hot", "aronu_hot_full", "jou_hot_restart"):
            continue
        folder = output / "attempts" / name
        path = next((folder / fname for fname in ("result.json", "recovered_result.json") if (folder / fname).is_file()), None)
        if path is None:
            continue
        record = read(path)
        z = np.asarray(record["result"]["grid"])
        profile = np.asarray(record["result"]["profile"])
        color, style, label = styles[info["source"]]
        if not info["accepted"]:
            style, label = ":", f"{label} wall-limit iterate"
        axes[0].plot(z, profile[4] - 273.15, style, color=color, label=label)
        axes[1].plot(z, profile[2, 0] - profile[2], style, color=color)
        axes[2].plot(z, profile[3], style, color=color)
    axes[0].scatter(positions, measured, facecolors="white", edgecolors="black", label="Morgan Table C2", zorder=6)
    axes[0].legend(frameon=False, ncols=2, fontsize=9)
    for ax, label in zip(axes, ["Liquid temperature (°C)", "Net CO₂ uptake (mol/s)", "Gas water flow (mol/s)"], strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Height above gas inlet (m)")
    axes[-1].set_xlim(0, 6)
    fig.savefig(output / "profiles.png", dpi=150)


def main(output):
    positions, measured = taps()
    attempts_dir = output / "attempts"
    names = sorted({p.name for p in attempts_dir.iterdir() if p.is_dir()} | {p.stem for p in attempts_dir.glob("*.log")})
    folders = [attempts_dir / name for name in names]
    attempts = [summarize(folder, positions, measured) for folder in folders]
    write(output / "summary.json", dict(tap_z_m=positions, morgan_table_c2_c=measured, attempts=attempts))
    columns = list(dict.fromkeys(key for item in attempts for key in item))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(attempts)
    plot(attempts, positions, measured, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", type=Path)
    args = parser.parse_args()
    if args.recover:
        recover(args.recover)
    else:
        main(OUTPUT)
