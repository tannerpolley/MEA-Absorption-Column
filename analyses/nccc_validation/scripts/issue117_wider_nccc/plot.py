"""Render Issue 117 figures from the published CSV snapshots."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ANALYSIS = Path(__file__).resolve().parents[2]
STUDY = ANALYSIS / "results/runs/issue117_wider_nccc"
OUTPUT = ANALYSIS.parents[1] / ".pse-runs/nccc_validation/issue117_wider_nccc"
REDUCED, SPECIES = "finite_rate_film", "species_film"
FILMS = (REDUCED, SPECIES)
PHASES = {"liquid": ("#0072B2", "s"), "vapor": ("#D55E00", "^")}
REGIMES = {
    "1-bed uncooled": ("#0072B2", "o"),
    "2-bed uncooled": ("#D55E00", "s"),
    "3-bed intercooled": ("#009E73", "^"),
}
IC = ("K4", "K6", "K6-corrected", "K9", "3A")


def legend_marker(color, marker, label, filled=True):
    return Line2D(
        [],
        [],
        marker=marker,
        color=color,
        markerfacecolor=color if filled else "white",
        linestyle="none",
        label=label,
    )


def panel(ax, letter):
    ax.text(
        0.02, 0.98, f"({letter})", transform=ax.transAxes, va="top", fontweight="bold"
    )


def numeric(frame, columns):
    for col in columns:
        assert np.isfinite(frame[col].to_numpy()).all(), col


def parity(frame):
    species_cases = set(frame.loc[frame.film == SPECIES, "case"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.85))
    fig.subplots_adjust(bottom=0.24, left=0.10, right=0.98, wspace=0.32)
    for ax, measured, predicted, units, letter in zip(
        axes,
        ("measured_capture_pct", "measured_rich_loading"),
        ("capture_pct", "rich_loading"),
        ("capture (%)", "rich loading (mol CO₂/mol MEA)"),
        "ab",
        strict=True,
    ):
        limits = [
            frame[measured].min(),
            frame[measured].max(),
            frame[predicted].min(),
            frame[predicted].max(),
        ]
        for _, r in frame.iterrows():
            color, marker = REGIMES[r["regime"]]
            if letter == "a" and (
                r["film"] == SPECIES or r["case"] not in species_cases
            ):
                if pd.notna(r["capture_sd_pp"]):
                    low, high = (
                        r[measured] - r["capture_sd_pp"],
                        r[measured] + r["capture_sd_pp"],
                    )
                else:
                    low, high = sorted([r[measured], r["liquid_side_capture_pct"]])
                limits.extend((low, high))
                ax.hlines(r[predicted], low, high, color=color, lw=0.7, zorder=1)
                ax.plot(
                    [low, high],
                    [r[predicted]] * 2,
                    "|",
                    color=color,
                    markersize=3,
                    zorder=1,
                )
            ax.plot(
                r[measured],
                r[predicted],
                marker=marker,
                color=color,
                linestyle="none",
                markerfacecolor=color if r["film"] == SPECIES else "white",
                markersize=4.8,
                zorder=3,
            )
            if r["case"] == "K4" and "K4" not in species_cases:
                ax.annotate(
                    "K4 (reduced only)",
                    xy=(r[measured], r[predicted]),
                    xytext=(9, -13) if letter == "a" else (-9, 6),
                    textcoords="offset points",
                    ha="left" if letter == "a" else "right",
                    va="center",
                    fontsize=7.5,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.65},
                )
        margin = 0.04 * (max(limits) - min(limits))
        lower, upper = min(limits) - margin, max(limits) + margin
        ax.plot([lower, upper], [lower, upper], color=".64", lw=1, zorder=0)
        ax.set(
            xlim=(lower, upper),
            ylim=(lower, upper),
            xlabel=f"Measured {units}",
            ylabel=f"Predicted {units}",
            aspect="equal",
        )
        panel(ax, letter)
    handles = [legend_marker(c, m, group) for group, (c, m) in REGIMES.items()]
    handles += [
        legend_marker(".25", "o", "Reduced", filled=False),
        legend_marker(".25", "o", "Species-resolved"),
    ]
    fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.015))
    return fig


def temperature_panel(ax, profiles, observations, suffix=None, indices=None):
    case = profiles["case"].iloc[0]
    for film in FILMS:
        by_film = profiles[profiles["film"] == film]
        for phase, (color, marker) in PHASES.items():
            ax.plot(
                by_film["z_m"],
                by_film[f"{phase}_K"] - 273.15,
                color=color,
                linestyle="-" if film == SPECIES else "--",
                marker=marker if film == SPECIES else None,
                markersize=2.4,
                markevery=max(1, len(by_film) // 7),
                linewidth=1.35,
            )
    ax.plot(
        observations["z_m"],
        observations["observed_K"] - 273.15,
        "o",
        markersize=3.6,
        markerfacecolor="white",
        markeredgecolor="black",
        zorder=5,
    )
    for z in indices or ():
        ax.axvline(z, color=".78", linewidth=0.7, zorder=0)
    ax.set_xlim(-0.2, profiles["z_m"].max() + 0.2)
    ax.set_title(case if suffix is None else f"{case}{suffix}", fontsize=9)


def temperature_legend():
    return [
        *[
            Line2D(
                [], [], color=color, marker=marker, markersize=3, label=phase.title()
            )
            for phase, (color, marker) in PHASES.items()
        ],
        Line2D([], [], color=".2", linestyle="-", label="Species-resolved"),
        Line2D([], [], color=".2", linestyle="--", label="Reduced"),
        legend_marker("black", "o", "Packing tap", filled=False),
    ]


def gallery(profiles, taps, summary, cases, ncols):
    fig, axes = plt.subplots(
        2, ncols, figsize=(9.5 if ncols == 4 else 7.2, 5.5), sharex=True, sharey=True
    )
    temperatures = profiles[profiles.case.isin(cases)][
        ["liquid_K", "vapor_K"]
    ].to_numpy()
    observed = taps[taps.case.isin(cases)]["observed_K"].to_numpy()
    axes[0, 0].set_ylim(
        min(temperatures.min(), observed.min()) - 273.15 - 2.0,
        max(temperatures.max(), observed.max()) - 273.15 + 9.0,
    )
    for ax, case in zip(axes.flat, cases):
        selected = summary[(summary.case == case) & (summary.film == SPECIES)].iloc[0]
        suffix = "†" if case in {"1C", "2C", "3C", "3D"} else ""
        temperature_panel(
            ax,
            profiles[profiles.case == case],
            taps[(taps.case == case) & (taps.film == SPECIES)],
            suffix,
            indices=(6,) if ncols == 2 else (),
        )
        ax.text(
            0.04,
            0.94,
            f"{selected.capture_pct:.1f}% capture\n"
            f"Tap RMSE {selected.liquid_tap_rmse_K:.1f} / {selected.vapor_tap_rmse_K:.1f} K",
            transform=ax.transAxes,
            va="top",
            fontsize=7.1,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.8},
        )
    for ax in axes.flat[len(cases) :]:
        ax.set_visible(False)
    fig.supxlabel("Height from packing bottom (m)", y=0.095)
    fig.supylabel("Temperature (°C)", x=0.02)
    fig.subplots_adjust(
        left=0.095 if ncols == 2 else 0.075,
        right=0.985,
        bottom=0.18,
        top=0.94,
        hspace=0.26,
        wspace=0.16,
    )
    fig.legend(
        handles=temperature_legend(),
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.005),
    )
    return fig


def intercooled(profiles, taps, summary):
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.5))
    fig.subplots_adjust(
        left=0.10, right=0.98, top=0.96, bottom=0.16, wspace=0.30, hspace=0.43
    )
    selected = summary[summary.case.isin(IC)]
    k4_missing_species = not (
        (selected.case == "K4")
        & (selected.film == SPECIES)
        & (selected.prediction_status == "accepted")
    ).any()
    positions = np.arange(len(IC))
    for ax, field, label, letter in zip(
        axes[0],
        ("capture_error_pp", "rich_loading_error"),
        ("Capture error (pp)", "Rich loading error (mol/mol)"),
        "ab",
        strict=True,
    ):
        ax.axhline(0, color=".68", lw=0.8, zorder=0)
        for film in FILMS:
            data = selected[selected.film == film].set_index("case").loc[list(IC)]
            x = positions + (0.10 if film == SPECIES else -0.10)
            accepted = data.prediction_status == "accepted"
            ax.plot(
                x[accepted],
                data.loc[accepted, field],
                linestyle="none",
                marker="o",
                color="#0072B2",
                markerfacecolor="#0072B2" if film == SPECIES else "white",
                markersize=5,
            )
        ax.set(
            xticks=positions,
            xticklabels=["K4", "K6", "K6 corr.", "K9", "3A"],
            ylabel=label,
        )
        ax.tick_params(axis="x", pad=2)
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.12 * (top - bottom))
        panel(ax, letter)
    axes[0, 1].legend(
        handles=[
            legend_marker("#0072B2", "o", "Reduced", False),
            legend_marker("#0072B2", "o", "Species-resolved"),
        ],
        loc="lower right",
    )
    ax = axes[1, 0]
    colors = ("#0072B2", "#D55E00", "#D55E00", "#009E73", "#282828")
    styles = ("-", "-", "--", "-.", ":")
    for case, color, style, marker in zip(
        IC, colors, styles, ("s", "o", "+", "^", "D"), strict=True
    ):
        reduced_only = case == "K4" and k4_missing_species
        chosen_film = REDUCED if reduced_only else SPECIES
        all_beds = profiles[(profiles.case == case) & (profiles.film == chosen_film)]
        label = "K4 (reduced)" if reduced_only else case
        for bed, data in all_beds.groupby("bed_from_bottom"):
            ax.plot(
                data.z_m,
                data.gas_minus_bulk_Pa / 1000,
                color=color,
                linestyle="--" if reduced_only else style,
                marker=marker,
                markersize=2.4,
                markevery=max(1, len(data) // 4),
                label=label if bed == 1 else None,
            )
    for z in (6, 12):
        ax.axvline(z, color=".70", lw=0.75, zorder=0)
    ax.set(
        xlabel="Height from packing bottom (m)",
        ylabel="Bulk CO₂ driving force (kPa)",
        xlim=(-0.2, 18.2),
    )
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + 0.25 * (top - bottom))
    ax.legend(ncol=2, loc="upper right", fontsize=7)
    panel(ax, "c")
    ax = axes[1, 1]
    temperature_panel(
        ax,
        profiles[profiles.case == "3A"],
        taps[(taps.case == "3A") & (taps.film == SPECIES)],
        indices=(6, 12),
    )
    ax.set(xlabel="Height from packing bottom (m)", ylabel="Temperature (°C)")
    panel(ax, "d")
    fig.legend(
        handles=temperature_legend(),
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(STUDY / "capture_and_loading_summary.csv")
    taps = pd.read_csv(STUDY / "temperature_taps.csv")
    profiles = pd.read_csv(STUDY / "axial_profiles.csv")
    accepted = summary[summary.prediction_status == "accepted"]
    numeric(
        accepted,
        [
            "measured_capture_pct",
            "capture_pct",
            "measured_rich_loading",
            "rich_loading",
        ],
    )
    numeric(taps, ["z_m", "observed_K", "liquid_K", "vapor_K"])
    numeric(profiles, ["z_m", "liquid_K", "vapor_K", "gas_minus_bulk_Pa"])
    assert len(summary) == 32 and len(taps) == 158
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    figures = {
        "fig1_nccc_parity_by_regime": parity(accepted),
        "fig2_two_bed_temperature_profiles": gallery(
            profiles, taps, summary, ("1D", "2D", "3D", "4D"), 2
        ),
        "fig3_one_bed_temperature_gallery": gallery(
            profiles, taps, summary, tuple(f"{i}C" for i in range(1, 8)), 4
        ),
        "fig4_intercooled_profiles_and_driving_force": intercooled(
            profiles, taps, summary
        ),
    }
    for name, figure in figures.items():
        figure.savefig(
            output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        figure.savefig(output / f"{name}.png", dpi=300)
        plt.close(figure)


if __name__ == "__main__":
    main()
