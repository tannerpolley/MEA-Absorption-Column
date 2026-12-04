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
    parser.add_argument("--attempts-dir", type=Path, default=HERE / "attempts")
    parser.add_argument("--projected", default="projected_17", help="Coarse projection attempt label")
    parser.add_argument("--mesh", default="mesh_33", help="Mesh continuation attempt label")
    parser.add_argument("--polished", default="polished_17", help="Damped correction attempt label")
    args = parser.parse_args()
    series = (
        (args.projected, "Projected seed, 17 nodes/bed", "#0072B2", "o"),
        (args.mesh, "Mesh continuation, 33 nodes/bed", "#008162", "s"),
        (args.polished, "Damped corrections, 17 nodes/bed", "#92478F", "^"),
    )
    trajectories = []
    for label, legend, color, marker in series:
        path = args.attempts_dir / label / "iterations.jsonl"
        iterations = read_log(path)
        if not iterations:
            parser.error(f"No iteration records in {path}")
        trajectories.append((iterations, legend, color, marker))
    path = args.attempts_dir / args.projected / "projection.jsonl"
    projection = read_log(path)
    if len(projection) != 51:
        parser.error(f"Expected 51 coarse projection records in {path}")

    prior = read_attempt(PRIOR / "species_17")["result"]["solver_statistics"]["iterations"]["inf_pr"]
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
    for iterations, legend, color, marker in trajectories:
        outer.plot([row["iteration"] for row in iterations], [row["g_inf"] for row in iterations],
                   color=color, marker=marker, markersize=3, label=legend)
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
