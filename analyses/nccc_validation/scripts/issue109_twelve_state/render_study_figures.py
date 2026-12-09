"""Render the twelve-state reference profiles and matched perturbation responses."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ANALYSES = Path(__file__).resolve().parents[3]
RUN = ANALYSES / "nccc_validation/results/runs/issue109_twelve_state"
OUTPUT = ANALYSES.parent / ".pse-runs/nccc_validation/issue109_twelve_state"
RESPONSE_SOURCES = (
    RUN,
    ANALYSES / "liquid_density/results/runs/issue109_twelve_state",
    ANALYSES / "transport_sensitivity/results/runs/issue109_twelve_state",
)


def response_csv(directory, study, result):
    rows = []
    for row in result:
        if not row["response"]:
            continue
        response = row["response"]
        for i, nodes in enumerate((65, 129)):
            row_values = dict(
                case=row["case"], quantity=row["quantity"], value=row["value"],
                nodes=nodes, source=row["runs"][i]["path"], reference=row["reference_runs"][i]["path"],
                capture_pct=row["runs"][i]["capture_pct"], peak_liquid_K=row["runs"][i]["peak_liquid_K"],
                capture_response_pp=response["capture_pct"][f"at_{nodes}"],
                peak_liquid_response_K=response["peak_liquid_K"][f"at_{nodes}"],
                capture_response_mesh_change_pp=response["capture_pct"]["response_change_65_to_129"],
                peak_liquid_response_mesh_change_K=response["peak_liquid_K"]["response_change_65_to_129"],
            )
            if study == "gas_basis" and row["dry_minus_wet_with_pcsaft_humidity"]:
                dry = row["dry_minus_wet_with_pcsaft_humidity"]
                row_values.update(
                    capture_dry_minus_wet_pp=dry["capture_pct"][f"at_{nodes}"],
                    peak_liquid_dry_minus_wet_K=dry["peak_liquid_K"][f"at_{nodes}"],
                )
            rows.append(row_values)
    if not rows:
        return []
    path = directory / f"{study}_responses.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        output.writeheader()
        output.writerows(rows)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def label(row):
    quantity = row["quantity"]
    if not quantity:
        return row["case"]
    if quantity == "unity":
        return "Unity"
    name = {
        "co2_water": "CO₂–water", "mea_water": "MEA–water", "R4": "R4", "R5": "R5",
        "liquid_flow": "Liquid flow", "loading": "Loading", "liquid_temperature": "Inlet temperature",
        "viscosity": "Viscosity", "diffusivity": "CO₂ diffusivity", "transfer": r"$k_L$",
    }[quantity]
    unit = {"liquid_temperature": " K", "loading": " mol/mol"}.get(quantity, "")
    return f"{name}, {row['value']}{unit}"


def render_responses(directory, study, rows):
    fields = ("capture_response_pp", "peak_liquid_response_K")
    if study == "gas_basis":
        fields = ("capture_dry_minus_wet_pp", "peak_liquid_dry_minus_wet_K")
        if any(not row.get(field) for row in rows for field in fields):
            return
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.25, 3.2), layout="constrained")
    for ax, field, title in zip(
        axes, fields,
        ("Capture change\n(percentage points)", "Peak liquid temperature\nchange (K)"), strict=True,
    ):
        ax.axvline(0., color="0.45", lw=.8, ls=":")
        for n, marker, face in ((65, "s", "none"), (129, "o", "#0072B2")):
            plotted = [row for row in rows if int(row["nodes"]) == n and row["quantity"] != "unity"]
            ax.plot([float(row[field]) for row in plotted], range(len(plotted)), linestyle="none",
                    color="#0072B2", marker=marker, markerfacecolor=face,
                    markersize=6.5 if n == 65 else 5., label=f"{n} nodes")
        ax.set_yticks(range(len(plotted)), [label(row) for row in plotted])
        ax.set_xlabel(title)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", alpha=.15)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.savefig(directory / f"{study}_responses.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def render_case_3c(output):
    with (RUN / "case_3c_profiles.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["axial_nodes"] == "129"]
    z = [float(row["z_over_H"]) for row in rows]
    fig, axes = plt.subplots(3, 2, figsize=(6.35, 6.1), layout="constrained", sharex=True)
    plots = (
        ("CO₂ flow (mol/s)", [("liquid_apparent_carbon-dioxide_mol_s", "Liquid"), ("vapor_apparent_carbon-dioxide_mol_s", "Vapor")]),
        ("Temperature (K)", [("liquid_K", "Liquid"), ("vapor_K", "Vapor")]),
        ("Liquid CO₂-bearing species (mol/s)", [
            ("liquid_true_carbamate-anion_mol_s", "Carbamate"),
            ("liquid_true_bicarbonate-anion_mol_s", "Bicarbonate"),
            ("liquid_true_carbonate-anion_mol_s", "Carbonate"),
            ("liquid_true_carbon-dioxide_mol_s", "Molecular CO₂"),
        ]),
        ("CO₂ fugacity (Pa)", [("liquid_fugacity_carbon-dioxide_Pa", "Liquid"), ("vapor_fugacity_carbon-dioxide_Pa", "Vapor")]),
        ("CO₂ flux (mol/(m² s))", [("co2_flux_mol_m2_s", "")]),
        ("CO₂ resistance (Pa m² s/mol)", [
            ("manifold_resistance", "Manifold"), ("kinetic_resistance", "Kinetic"), ("gas_resistance", "Gas"),
        ]),
    )
    for ax, (ylabel, series) in zip(axes.flat, plots, strict=True):
        for (field, name), color, ls in zip(series, ("#0072B2", "#D55E00", "#009E73", "#CC79A7"), ("-", "--", ":", "-.")):
            ax.plot(z, [float(row[field]) for row in rows], color=color, linestyle=ls, label=name)
        ax.set(xlim=(0, 1), ylabel=ylabel)
        ax.grid(alpha=.15)
        if len(series) > 1:
            ax.legend(loc="best", frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(r"Normalized packed height, $z/H$")
    fig.savefig(output / "case_3c_profiles.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    render_case_3c(output)
    for directory in RESPONSE_SOURCES:
        source = directory / "responses.json"
        if not source.exists():
            continue
        for study, result in json.loads(source.read_text()).items():
            rows = response_csv(output, study, result)
            if rows and all(row["response"] for row in result):
                render_responses(output, study, rows)


if __name__ == "__main__":
    main()
