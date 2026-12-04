"""Render the successful and rejected K4 initialization trajectories."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run import HERE, PRIOR
from summarize import read_attempt, read_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prior = read_attempt(PRIOR / "species_17")["result"]["solver_statistics"]["iterations"]["inf_pr"]
    projected = HERE / "attempts" / "projected_17"
    projection = read_log(projected / "projection.jsonl")
    assert len(projection) == 51
    fig, (film, outer) = plt.subplots(1, 2, figsize=(9.6, 3.7), layout="constrained")
    z = [row["height_m"] for row in projection]
    for side, label, color, marker in (("before", "Reduced-film seed", "#B24D19", "o"),
                                       ("after", "After projection", "#0072B2", "x")):
        film.scatter(z, [row[f"{side}_inf"] for row in projection],
                     color=color, marker=marker, label=label, s=19)
    for z_cool in (6, 12):
        film.axvline(z_cool, color="0.75", linewidth=0.8)
    film.set(xlabel="Elevation above column bottom (m)",
             ylabel="Largest scaled algebraic residual", yscale="log",
             title="Fixed bulk at 51 axial nodes")
    film.legend(frameon=False, loc="center left")
    outer.plot(np.arange(len(prior)), prior, color="#B24D19", linestyle=":",
               label="Issue 117 reduced seed, 17 nodes/bed")
    for folder, label, color, marker in (
        ("projected_17", "Projected seed, 17 nodes/bed", "#0072B2", "o"),
        ("mesh_33", "Mesh continuation, 33 nodes/bed", "#008162", "s"),
        ("polished_17", "Damped corrections, 17 nodes/bed", "#92478F", "^"),
    ):
        iterations = read_log(HERE / "attempts" / folder / "iterations.jsonl")
        if iterations:
            outer.plot([row["iteration"] for row in iterations], [row["g_inf"] for row in iterations],
                       color=color, marker=marker, markersize=3, label=label)
    outer.axhline(1e-7, color="0.3", linestyle="--", linewidth=0.8, label="Column limit")
    outer.set(xlabel="Outer IPOPT iteration", ylabel="Largest scaled column residual",
              yscale="log", title="Original column equations")
    outer.legend(frameon=False, fontsize=8, loc="center right")
    for axis in (film, outer):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="0.91", linewidth=0.65)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
