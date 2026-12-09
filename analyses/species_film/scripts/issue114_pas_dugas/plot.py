"""Plot the matched loading-group calibration and the rich 60 °C holdout."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANALYSIS = Path(__file__).resolve().parents[2]
RUN = ANALYSIS / "results/runs/issue114_pas_dugas"
OUTPUT = ANALYSIS.parents[1] / ".pse-runs/species_film/issue114_pas_dugas"
MODELS = {"fit_a": ("Fit A", "#0072B2", "o"), "pas": ("Provisional PAS", "#D55E00", "s")}


def table(name):
    with (RUN / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    groups = table("dugas_groups.csv")
    rows = [r for r in table("dugas_predictions.csv") if r["group"] == "7"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (rates, flux) = plt.subplots(1, 2, figsize=(8.25, 3.7), layout="constrained")
    rates.set(title="40 °C calibration groups", xlabel="Loading (mol CO₂/mol MEA)",
              ylabel="Group-optimal rate multiplier", xticks=[.252, .351, .432])
    flux.set(title="60 °C holdout at loading 0.496", xlabel="Wet inlet CO₂ partial pressure (kPa)",
             ylabel="CO₂ flux (mmol m⁻² s⁻¹)")
    flux.axhline(0, color="0.5", lw=.8, ls=":", zorder=0)
    handles = []
    for model, (label, color, marker) in MODELS.items():
        selected = [r for r in groups if r["dataset"] == model and r["split"] == "train"
                    and r["temperature_K"] == "313.15"]
        handle, = rates.plot([float(r["loading"]) for r in selected],
                             [float(r["group_best_multiplier"]) for r in selected], marker=marker,
                             linestyle="none", markerfacecolor="none", color=color, ms=6, label=label)
        handles.append(handle)
        predicted = [r for r in rows if r["dataset"] == model]
        flux.plot([float(r["inlet_wet_Pa"]) / 1000 for r in predicted],
                  [float(r["predicted_flux_mol_m2_s"]) * 1000 for r in predicted], marker=marker,
                  linestyle="none", markerfacecolor="none", color=color, ms=6)
    observed = [r for r in rows if r["dataset"] == "fit_a"]
    data, = flux.plot([float(r["inlet_wet_Pa"]) / 1000 for r in observed],
                     [float(r["flux_mol_m2_s"]) * 1000 for r in observed], "xk", ms=6, label="Dugas")
    rates.set_ylim(bottom=0)
    fig.legend(handles=[*handles, data], loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / "dugas_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
