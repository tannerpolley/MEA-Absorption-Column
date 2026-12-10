"""Render the twelve-state capture and liquid temperatures from retained runs."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "scripts"))
from check_analysis_authority import resolve_artifact

OUTPUT = REPO / ".pse-runs/nccc_validation/twelve_state_display"
SPECIES_NODES = "65"
STEM = "twelve-state-capture-temperatures"
NODES = 129
CASES = tuple(f"{i}C" for i in range(1, 8))
TEMPERATURE_CASES = ("3C", "6C", "7C")
FILMS = {
    "finite_rate_epcsaft_henry": ("Reduced finite rate, ePC-SAFT Henry", "#0072B2", "o", "-"),
    "finite_rate": (r"Reduced finite rate, N$_2$O-analogy Henry", "#D55E00", "s", "--"),
    "manifold": ("Equilibrium manifold", "#009E73", "^", "None"),
    "enhancement": ("Enhancement factor", "#CC79A7", "x", "None"),
}
TEMPERATURE_FILMS = ("finite_rate_epcsaft_henry", "finite_rate")
FIELDS = (
    "case_id", "film", "axial_nodes", "observed_capture_pct", "predicted_capture_pct",
    "z_over_H", "liquid_temperature_K", "reported_temperature_K", "source",
)


def capture_and_temperature(summary, mesh_index, summary_path, tap_path, attempts):
    summary_source = summary_path.relative_to(REPO)
    with tap_path.open(newline="") as stream:
        taps = [row for row in csv.DictReader(stream) if row["case_id"] in TEMPERATURE_CASES]

    for film in FILMS:
        cases = {row["case"]: row for row in summary["films"][film]}
        assert set(cases) == set(CASES), film
        for case in CASES:
            row = cases[case]
            run = row["runs"][mesh_index]
            capture = row["capture_pct"][mesh_index]
            assert run["nodes"] == NODES and run["capture_pct"] == capture, (film, case)
            yield dict(case_id=case, film=film, axial_nodes=NODES,
                       observed_capture_pct=row["measured_capture_pct"],
                       predicted_capture_pct=capture, source=summary_source)

            if case not in TEMPERATURE_CASES or film not in TEMPERATURE_FILMS:
                continue
            attempt_path = attempts[film, case]
            if attempt_path != REPO / run["path"]:
                raise ValueError(f"{film}, {case}: {attempt_path} differs from the summary's {run['path']}")
            attempt = json.loads(attempt_path.read_text())
            result = attempt["result"]
            z = np.asarray(result["grid"])
            liquid_K = np.asarray(result["profile"][4])  # Liquid temperature state.
            assert z.shape == liquid_K.shape == (NODES,), (film, case)
            assert z[0] == 0 and np.all(np.diff(z) > 0), (film, case)
            assert np.isfinite(liquid_K).all(), (film, case)
            case_taps = [tap for tap in taps if tap["case_id"] == case]
            assert len(case_taps) == 5, case
            tap_z = np.array([float(tap["Position"]) for tap in case_taps])
            tap_liquid_K = [float(tap[f"{film}_liquid_K"]) for tap in case_taps]
            # Verify the selected curve at the source's tap positions and orientation.
            np.testing.assert_array_equal(np.interp(tap_z * z[-1], z, liquid_K), tap_liquid_K)
            for height, temperature in zip(z / z[-1], liquid_K):
                yield dict(case_id=case, film=film, axial_nodes=NODES, z_over_H=height,
                           liquid_temperature_K=temperature, source=run["path"])

    for tap in taps:
        yield dict(case_id=tap["case_id"], z_over_H=tap["Position"],
                   reported_temperature_K=tap["reported_K"], source=tap_path.relative_to(REPO))


def render(rows, summary, mesh_index, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(6.35, 6.3), layout="constrained")
    capture = axes[0, 0]
    capture.plot([58, 102], [58, 102], color="0.4", linestyle=":", linewidth=1, zorder=1)
    capture.set(xlim=(58, 102), ylim=(58, 102), xticks=range(60, 101, 10),
                yticks=range(60, 101, 10), xlabel="Observed CO₂ capture (%)",
                ylabel="Predicted CO₂ capture (%)")
    capture.set_aspect("equal", adjustable="box")
    capture.set_title("(a) Capture", loc="left")

    handles = []
    for order, (film, (label, color, marker, line)) in enumerate(FILMS.items()):
        points = [row for row in rows if row["film"] == film and row["predicted_capture_pct"]]
        # Keep the enhancement crosses visible inside the open markers near parity.
        zorder = 6 if film == "enhancement" else 5 - order
        (artist,) = capture.plot(
            [float(row["observed_capture_pct"]) for row in points],
            [float(row["predicted_capture_pct"]) for row in points],
            linestyle="None", marker=marker, color=color, markerfacecolor="none",
            markersize=5.5, markeredgewidth=1.1, zorder=zorder,
        )
        expected = {row["case"]: row for row in summary["films"][film]}
        assert [row["case_id"] for row in points] == list(CASES), film
        assert [int(row["axial_nodes"]) for row in points] == [NODES] * len(CASES), film
        np.testing.assert_array_equal(artist.get_xdata(),
                                      [expected[case]["measured_capture_pct"] for case in CASES])
        np.testing.assert_array_equal(artist.get_ydata(),
                                      [expected[case]["capture_pct"][mesh_index] for case in CASES])
        handles.append(Line2D([], [], color=color, linestyle=line, marker=marker,
                              markerfacecolor="none", markersize=5.5, label=label))

    capture_points = {row["case_id"]: row for row in rows
                      if row["film"] == "finite_rate" and row["predicted_capture_pct"]}
    for case in TEMPERATURE_CASES:
        point = capture_points[case]
        capture.annotate(
            case, (float(point["observed_capture_pct"]), float(point["predicted_capture_pct"])),
            xytext=(5, -8), textcoords="offset points", fontsize=8, va="top",
        )

    for panel, ax, case in zip("bcd", list(axes.flat)[1:], TEMPERATURE_CASES):
        case_rows = [row for row in rows if row["case_id"] == case and row["z_over_H"]]
        for film in TEMPERATURE_FILMS:
            _, color, _, line = FILMS[film]
            profile = [row for row in case_rows if row["film"] == film]
            ax.plot([float(row["z_over_H"]) for row in profile],
                    [float(row["liquid_temperature_K"]) for row in profile],
                    color=color, linestyle=line, linewidth=1.6)
        taps = [row for row in case_rows if row["reported_temperature_K"]]
        ax.plot([float(row["z_over_H"]) for row in taps],
                [float(row["reported_temperature_K"]) for row in taps],
                linestyle="None", marker="x", color="black", markersize=5.5, zorder=4,
                clip_on=False)
        ax.set(xlim=(0, 1), ylim=(316, 352), yticks=[320, 330, 340, 350],
               xticks=np.linspace(0, 1, 6), xlabel=r"Normalized packed height, $z/H$",
               ylabel="Liquid temperature (K)")
        ax.set_title(f"({panel}) Case {case}", loc="left")

    for ax in axes.flat:
        ax.grid(alpha=0.2)
    measured = Line2D([], [], linestyle="None", marker="x", color="black",
                      markersize=5.5, label="Measured packing temperature")
    parity = Line2D([], [], color="0.4", linestyle=":", linewidth=1, label="Parity")
    fig.legend(handles=[handles[0], handles[1], measured, handles[2], handles[3], parity],
               loc="outside upper center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(output / f"{STEM}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def capture_table(summary, summary_path, tap_statistics, species_capture, species_summary, target):
    films = tuple(FILMS)
    cases = {film: {r["case"]: r for r in summary["films"][film]} for film in films}
    with species_capture.open(newline="") as stream:
        species = {r["case"]: float(r["capture_pct"]) for r in csv.DictReader(stream)
                   if r["film"] == "species_film" and r["axial_nodes"] == SPECIES_NODES}
    metrics = {m["axial_nodes"]: m for m in json.loads(species_summary.read_text())["metrics"]
               if m["film"] == "species_film"}
    assert tuple(species) == CASES
    source = summary_path.relative_to(REPO)
    lines = [
        f"% Source: {source} and tap_temperatures.json;",
        f"% species-resolved film: {species_capture.relative_to(REPO)} and summary.json.",
        r"\begin{table}[pos=htbp]",
        r"\centering",
        r"\small",
        r"\caption{Capture and packing-temperature errors of the species-resolved and comparison films for NCCC Cases 1C--7C.",
        r"The species-resolved predictions use 65 axial nodes and 96 film cells; the other films use 129 nodes.",
        r"Capture mean absolute errors (MAE) cover the seven cases.",
        r"Temperature root-mean-square errors (RMSE) cover 35 packing taps from Morgan et al.\ \cite{Morgan2020}.",
        r"The reduced finite-rate columns differ in interfacial Henry coefficient.}",
        r"\label{tab:twelve-state-capture}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l S[table-format=2.1] *{5}{S[table-format=2.2]}@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Reduced finite rate} & & \\",
        r"\cmidrule(lr){4-5}",
        r"Case & {Observed} & {Species-resolved} & {ePC-SAFT Henry} & {\NtwoO{} analogy} & {Manifold} & {Enhancement} \\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Capture (\%)}} \\",
    ]
    for case in CASES:
        observed = cases[films[0]][case]["measured_capture_pct"]
        predictions = [f"{cases[film][case]['capture_pct'][-1]:.2f}" for film in films]
        lines.append(" & ".join([case, f"{observed:.1f}", f"{species[case]:.2f}", *predictions]) + r" \\")
    lines.extend([r"\addlinespace", r"\multicolumn{7}{@{}l}{\emph{Capture MAE (percentage points)}} \\"])
    for i, nodes in enumerate(summary["axial_nodes"]):
        errors = [f"{summary['mean_absolute_error_1C_to_7C_pp'][film][i]:.2f}" for film in films]
        lead = f"{metrics[nodes]['capture_mae_pp']:.2f}" if nodes in metrics else "{--}"
        lines.append(" & ".join([f"{nodes} nodes", "", lead, *errors]) + r" \\")
    lines.extend([r"\addlinespace", r"\multicolumn{7}{@{}l}{\emph{Packing-temperature RMSE (K)}} \\"])
    for phase in ("liquid", "vapor"):
        errors = [f"{tap_statistics['all_taps'][f'{film}_{phase}_K']['rmse_K']:.2f}" for film in films]
        lead = f"{metrics[int(SPECIES_NODES)][f'{phase}_rmse_K']:.2f}"
        lines.append(" & ".join([phase.capitalize(), "", lead, *errors]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}"])
    target.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="Write the LaTeX capture and temperature table")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    def artifact(study, key):
        return Path(resolve_artifact(REPO, study, key, tier="current")["absolute_path"])

    summary_path = artifact("nccc_validation", "issue109_summary")
    taps = artifact("nccc_validation", "issue109_tap_temperatures")
    attempts = {
        (film, case): artifact("nccc_validation", f"{issue}_{case.lower()}_n129_attempt")
        for film, issue in (("finite_rate_epcsaft_henry", "issue103"), ("finite_rate", "issue109"))
        for case in TEMPERATURE_CASES
    }
    summary = json.loads(summary_path.read_text())
    mesh_index = summary["axial_nodes"].index(NODES)
    rows = list(capture_and_temperature(summary, mesh_index, summary_path, taps, attempts))
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output / f"{STEM}.csv"
    with snapshot.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with snapshot.open(newline="") as stream:
        render(list(csv.DictReader(stream)), summary, mesh_index, args.output)
    if args.table:
        statistics = artifact("nccc_validation", "issue109_tap_statistics")
        species_capture = artifact("species_film", "seven_case_capture")
        species_summary = artifact("species_film", "seven_case_summary")
        capture_table(summary, summary_path, json.loads(statistics.read_text()),
                      species_capture, species_summary, args.table)


if __name__ == "__main__":
    main()
