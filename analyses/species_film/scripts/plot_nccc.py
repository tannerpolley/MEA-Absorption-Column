"""Render the seven-case capture errors and the 7C liquid-temperature profile."""
import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from column_nccc import CASES
from film_cases import ROOT
from summarize_nccc import csv_rows

sys.path.insert(0, str(ROOT / "scripts"))
from check_analysis_authority import resolve_artifact

FILMS = {
    "enhancement": ("Enhancement", "#CC79A7", "x", ":"),
    "manifold": ("Equilibrium manifold", "#009E73", "^", "-."),
    "finite_rate_epcsaft_henry": ("Reduced finite rate", "#0072B2", "o", "--"),
    "species_film": ("Species-resolved", "#D55E00", "s", "-"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".pse-runs/species_film/seven_case_display", help="Directory for the PNG and PDF")
    output = parser.parse_args().output

    capture, profiles, taps = (
        csv_rows(Path(resolve_artifact(ROOT, "species_film", key, tier="current")["absolute_path"]))
        for key in ("seven_case_capture", "seven_case_axial_profiles", "seven_case_temperature_taps")
    )
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    fig, (errors, thermal) = plt.subplots(1, 2, figsize=(8.0, 3.9), layout="constrained")
    errors.axhline(0, color="0.45", lw=.8, ls=":")
    errors.set(xticks=range(len(CASES)), xticklabels=CASES,
               xlabel="NCCC case", ylabel="Predicted − measured capture (pp)")
    errors.set_title("(a) CO₂ capture", loc="left")
    thermal.set(xlabel="Liquid temperature (K)", ylabel="Height / packing height")
    thermal.set_title("(b) Case 7C liquid profile", loc="left")
    observed = [r for r in taps if r["case"] == "7C" and r["film"] == "enhancement"
                and r["axial_nodes"] == "129"]
    thermal.plot([float(r["observed_K"]) for r in observed], [float(r["z_over_H"]) for r in observed],
                 "D", color="black", ms=4, zorder=8)

    handles = []
    for offset, (film, (label, color, marker, line)) in zip(np.linspace(-.27, .27, 4), FILMS.items(), strict=True):
        nodes = "65" if film == "species_film" else "129"
        rows = [r for r in capture if r["film"] == film and r["axial_nodes"] == nodes]
        assert [r["case"] for r in rows] == list(CASES), (film, nodes)
        errors.plot(np.arange(len(rows)) + offset, [float(r["error_pp"]) for r in rows],
                    linestyle="none", marker=marker, color=color, markerfacecolor="none", ms=6)
        series = [r for r in profiles if r["case"] == "7C" and r["film"] == film and r["axial_nodes"] == nodes]
        assert len(series) == int(nodes), (film, nodes)
        thermal.plot([float(r["liquid_K"]) for r in series], [float(r["z_over_H"]) for r in series],
                     linestyle=line, color=color, lw=1.4)
        handles.append(Line2D([], [], label=label, color=color, marker=marker, markerfacecolor="none",
                              ls=line, ms=6))
    handles.append(Line2D([], [], label="Measured taps", color="black", marker="D", ls="none", ms=4))
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "capture_temperature.png", dpi=200)
    fig.savefig(output / "capture_temperature.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
