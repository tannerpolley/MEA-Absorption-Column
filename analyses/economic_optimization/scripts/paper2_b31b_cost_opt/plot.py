"""Render Paper 2 B31B economic-optimization figures from retained CSV/JSON data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "analyses/economic_optimization/results/runs/paper2_b31b_cost_opt"
OUTPUT = ROOT / ".pse-runs/economic_optimization/paper2_b31b_cost_opt"
DPI = 300

MODELS = {
    "P0": {"color": "#0072B2", "dark": "#004c78", "marker": "o", "line": "-", "label": "P0 (Fit A)", "short": "P0"},
    "PAS_prime": {"color": "#D55E00", "dark": "#964000", "marker": "s", "line": "--", "label": "PAS′", "short": "PAS′"},
}

COST_COMPONENTS = (
    ("capital", "Annualized CAPEX", "#1f4e79", True),
    ("fixed_om", "Fixed O&M", "#4a86b8", False),
    ("maintenance_materials", "Maint. materials", "#9cc2e5", False),
    ("steam", "LP steam", "#d95f02", True),
    ("electricity", "Electricity", "#e6ab02", False),
    ("mea", "MEA makeup", "#1b9e77", False),
    ("cooling_water", "Cooling water", "#7570b3", False),
)


def read_csv(name: str) -> list[dict[str, str]]:
    with (RUN / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(rel_path: str) -> dict:
    return json.loads((RUN / rel_path).read_text())


def cosine_grid(height: float, nodes: int) -> np.ndarray:
    xi = np.linspace(0.0, 1.0, nodes)
    grid = height * (1.0 - np.cos(np.pi * xi)) / 2.0
    grid[0], grid[-1] = 0.0, height
    return grid


def accepted_attempt(payload: dict) -> dict:
    for attempt in payload["attempts"]:
        if attempt.get("accepted"):
            return attempt
    raise ValueError(f"No accepted attempt in {payload.get('case_id')}")


def style_axis(ax, *, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, stem: str, output) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", dpi=DPI, facecolor="white")
    plt.close(fig)


def fmt_signed(val: float, decimals: int = 2) -> str:
    sign = "+" if val >= 0 else "−"
    return f"{sign}{abs(val):.{decimals}f}"


def plot_cost_breakdown(output) -> None:
    """Figure 1: Stacked cost breakdown and thermal-vs-economic trajectory."""
    optima_rows = read_csv("thermal_vs_economic_optima")
    optima = {(r["model"], r["case"]): r for r in optima_rows}

    acct_rows = read_csv("account_breakdown_optima")
    breakdown: dict[str, dict[str, float]] = {}
    for r in acct_rows:
        if r["metric"].startswith("cost_per_t/") or r["metric"] == "c_cap_usd_per_t":
            breakdown.setdefault(r["case_id"], {})[r["metric"]] = float(r["value"])

    stages = (
        ("stage1_thermal", "Stage 1\nThermal min"),
        ("stage2_fixed_geom_econ", "Stage 2\nFixed-geom. econ"),
        ("stage3_start_high", "Stage 3\n7-DOF econ"),
    )

    # Verify exact component conservation against retained total C_cap.
    for model in ("P0", "PAS_prime"):
        for stage_key, _ in stages:
            row = optima[(model, stage_key)]
            assert row["accepted"] == "True"
            cid = row["case_id"]
            parts = sum(breakdown[cid][f"cost_per_t/{k}"] for k, *_ in COST_COMPONENTS)
            assert abs(parts - float(row["c_cap_usd_per_t"])) < 1e-9, f"Cost mismatch in {cid}"

    fig = plt.figure(figsize=(10.9, 5.2), layout="constrained")
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.50, 1.0], wspace=0.08)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_traj = fig.add_subplot(gs[0, 1])

    # Panel (a): Grouped stacked bars
    x_centers = np.arange(len(stages), dtype=float)
    offsets = {"P0": -0.19, "PAS_prime": 0.19}
    bar_width = 0.33

    legend_handles = [
        mpatches.Patch(facecolor=comp_color, edgecolor="white", linewidth=0.5, label=comp_label)
        for _, comp_label, comp_color, _ in COST_COMPONENTS
    ]

    for s_idx, (stage_key, _) in enumerate(stages):
        for model in ("P0", "PAS_prime"):
            row = optima[(model, stage_key)]
            cid = row["case_id"]
            x = x_centers[s_idx] + offsets[model]
            bottom = 0.0
            for comp_key, _, comp_color, annotate_inside in COST_COMPONENTS:
                val = breakdown[cid][f"cost_per_t/{comp_key}"]
                ax_bar.bar(
                    x,
                    val,
                    width=bar_width,
                    bottom=bottom,
                    color=comp_color,
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=3,
                )
                if annotate_inside and val >= 10.0:
                    ax_bar.text(
                        x,
                        bottom + 0.5 * val,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        fontweight="bold",
                        color="white",
                        zorder=4,
                    )
                bottom += val

            total = float(row["c_cap_usd_per_t"])
            q_reb = float(row["q_reb_gj_per_t"])
            ax_bar.plot(
                [x - bar_width / 2, x + bar_width / 2],
                [total + 0.35, total + 0.35],
                color=MODELS[model]["color"],
                linewidth=2.2,
                solid_capstyle="butt",
                zorder=4,
            )
            ax_bar.text(
                x,
                total + 1.0,
                f"{total:.2f}\n({q_reb:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.7,
                linespacing=1.15,
                color=MODELS[model]["dark"],
                fontweight="bold",
            )
            ax_bar.text(
                x,
                -1.4,
                MODELS[model]["short"],
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color=MODELS[model]["dark"],
            )

    ax_bar.set_xticks(x_centers)
    ax_bar.set_xticklabels([label for _, label in stages], fontsize=9.0)
    ax_bar.tick_params(axis="x", length=0, pad=18)
    ax_bar.set_xlim(-0.55, len(stages) - 0.45)
    ax_bar.set_ylim(0.0, 66.5)
    ax_bar.set_ylabel("Capture cost (2018 USD/t CO₂)")
    ax_bar.set_title("(a) Capture-cost breakdown across stages", loc="left", fontweight="bold", pad=10)
    ax_bar.text(
        0.99,
        0.98,
        "Top label: total $C_{\\mathrm{cap}}$ (USD/t)\n(parentheses: $q_{\\mathrm{reb}}$, GJ/t)",
        transform=ax_bar.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        color="0.30",
    )
    style_axis(ax_bar, grid_axis="y")

    ax_bar.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        frameon=False,
        fontsize=8.0,
        handlelength=1.15,
        columnspacing=0.9,
        handletextpad=0.45,
    )

    # Panel (b): C_cap vs q_reb trajectory (thermal vs economic divergence)
    for model in ("P0", "PAS_prime"):
        st = MODELS[model]
        qs = [float(optima[(model, s)]["q_reb_gj_per_t"]) for s, _ in stages]
        cs = [float(optima[(model, s)]["c_cap_usd_per_t"]) for s, _ in stages]
        ax_traj.plot(
            qs,
            cs,
            linestyle=st["line"],
            color=st["color"],
            marker=st["marker"],
            markersize=6.8,
            linewidth=1.9,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=st["label"],
            zorder=4,
        )
        for idx in range(len(stages) - 1):
            xm = 0.52 * qs[idx] + 0.48 * qs[idx + 1]
            ym = 0.52 * cs[idx] + 0.48 * cs[idx + 1]
            dx = qs[idx + 1] - qs[idx]
            dy = cs[idx + 1] - cs[idx]
            ax_traj.annotate(
                "",
                xy=(xm + 0.08 * dx, ym + 0.08 * dy),
                xytext=(xm - 0.08 * dx, ym - 0.08 * dy),
                arrowprops={"arrowstyle": "-|>", "color": st["color"], "lw": 1.2, "mutation_scale": 10},
                zorder=5,
            )

    q_p0 = [float(optima[("P0", s)]["q_reb_gj_per_t"]) for s, _ in stages]
    c_p0 = [float(optima[("P0", s)]["c_cap_usd_per_t"]) for s, _ in stages]
    q_pas = [float(optima[("PAS_prime", s)]["q_reb_gj_per_t"]) for s, _ in stages]
    c_pas = [float(optima[("PAS_prime", s)]["c_cap_usd_per_t"]) for s, _ in stages]

    ax_traj.annotate(
        "Stage 1\nThermal min",
        xy=(q_p0[0], c_p0[0]),
        xytext=(q_p0[0] + 0.030, c_p0[0] + 0.45),
        fontsize=8.2,
        fontweight="bold",
        color="0.20",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": "0.50", "lw": 0.8},
    )
    ax_traj.annotate(
        "Stage 2\nFixed geom.",
        xy=(q_p0[1], c_p0[1]),
        xytext=(q_p0[1] + 0.032, c_p0[1] + 0.90),
        fontsize=8.2,
        fontweight="bold",
        color="0.20",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": "0.50", "lw": 0.8},
    )
    # Place Stage 3 callout cleanly in open lower-right space below P0 Stage 3 point
    ax_traj.annotate(
        "Stage 3\n7-DOF econ.",
        xy=(q_p0[2], c_p0[2]),
        xytext=(q_p0[2], c_p0[2] - 1.35),
        fontsize=8.2,
        fontweight="bold",
        color="0.20",
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "-", "color": "0.50", "lw": 0.8},
    )

    dq_p0 = q_p0[2] - q_p0[0]
    dc_p0 = c_p0[2] - c_p0[0]
    dq_pas = q_pas[2] - q_pas[0]
    dc_pas = c_pas[2] - c_pas[0]
    gap_s3 = c_pas[2] - c_p0[2]
    summary = (
        "Stage 1 → Stage 3 shift:\n"
        f"  P0:    {fmt_signed(dc_p0, 2)} USD/t, {fmt_signed(dq_p0, 2)} GJ/t\n"
        f"  PAS′: {fmt_signed(dc_pas, 2)} USD/t, {fmt_signed(dq_pas, 2)} GJ/t\n"
        f"Stage 3 gap (PAS′ − P0): {fmt_signed(gap_s3, 2)} USD/t"
    )
    ax_traj.text(
        0.03,
        0.04,
        summary,
        transform=ax_traj.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        linespacing=1.35,
        color="0.18",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f7f7f7", "edgecolor": "0.78", "linewidth": 0.7},
    )

    ax_traj.set_xlim(3.09, 3.455)
    ax_traj.set_ylim(44.8, 57.2)
    ax_traj.set_xlabel("Specific reboiler duty, $q_{\\mathrm{reb}}$ (GJ/t CO₂)")
    ax_traj.set_ylabel("Capture cost, $C_{\\mathrm{cap}}$ (2018 USD/t CO₂)")
    ax_traj.set_title("(b) Thermal vs. economic divergence", loc="left", fontweight="bold", pad=10)
    ax_traj.legend(frameon=False, fontsize=8.4, loc="lower left", bbox_to_anchor=(0.01, 0.28))
    style_axis(ax_traj, grid_axis="both")

    save_figure(fig, "cost_breakdown_thermal_vs_economic", output)


def plot_optimal_design_and_regret(output) -> None:
    """Figure 2: Optimal Stage 3 design, active axial profiles, and asymmetric transfer regret."""
    optima = {(r["model"], r["case"]): r for r in read_csv("thermal_vs_economic_optima")}
    regret_rows = {r["case_id"]: r for r in read_csv("cross_evaluation_regret")}

    s3_p0_json = read_json("attempts/P0_stage3_start_high.json")
    s3_pas_json = read_json("attempts/PAS_prime_stage3_start_high.json")
    tr_pas_json = read_json("attempts/PAS_prime_stage3_transfer_regret.json")
    minimax_json = read_json("diagnosis/transfer_minimax.json")

    att_p0 = accepted_attempt(s3_p0_json)
    att_pas = accepted_attempt(s3_pas_json)
    att_tr_pas = accepted_attempt(tr_pas_json)

    flood_cap = float(s3_p0_json["specification"]["f_flood_max"])
    t_ceil = float(s3_p0_json["specification"]["t_reb_max_k"])
    ha_lb = next(float(b["bound"]) for b in att_p0["active_bounds"] if b["name"] == "h_a_m")

    assert regret_rows["PAS_prime_stage3_transfer_regret"]["accepted"] == "True"
    assert regret_rows["P0_stage3_transfer_regret"]["accepted"] == "False"
    assert minimax_json["accepted"] is True
    minimax_flood_abs = max(minimax_json["observables"]["absorber_flooding_fraction"])
    minimax_flood_str = max(minimax_json["observables"]["stripper_flooding_fraction"])
    minimax_flood_peak = max(minimax_flood_abs, minimax_flood_str)
    assert minimax_flood_peak > flood_cap

    fig = plt.figure(figsize=(12.8, 7.7), layout="constrained")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.38], wspace=0.07)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.34, 1.0], hspace=0.14)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 1], hspace=0.12, wspace=0.13)

    # --- Panel (a): Side-by-side Stage 3 optimal design ---
    ax_des = fig.add_subplot(left_gs[0, 0])
    r_p0 = optima[("P0", "stage3_start_high")]
    r_pas = optima[("PAS_prime", "stage3_start_high")]

    design_specs = [
        ("h_a_m", "$H_a$ (m)", 1.0, ".2f", f"LB = {ha_lb:.0f} m"),
        ("d_a_m", "$D_a$ (m)", 1.0, ".2f", f"$f_{{\\mathrm{{flood}}}}$ = {flood_cap:.2f}"),
        ("h_s_m", "$H_s$ (m)", 1.0, ".2f", ""),
        ("d_s_m", "$D_s$ (m)", 1.0, ".2f", f"$f_{{\\mathrm{{flood}}}}$ = {flood_cap:.2f}"),
        ("alpha_lean", "$\\alpha_{\\mathrm{lean}}$ (mol/mol)", 1.0, ".3f", ""),
        ("p_reb_pa", "$P_{\\mathrm{reb}}$ (kPa)", 1e-3, ".1f", f"$T_{{\\mathrm{{reb}}}}$ = {t_ceil:.2f} K"),
        ("dt_hx_k", "$\\Delta T_{\\mathrm{HX}}$ (K)", 1.0, ".2f", ""),
        ("hx_area_m2", "$A_{\\mathrm{HX}}$ ($10^3$ m²)", 1e-3, ".2f", ""),
    ]

    ys = np.arange(len(design_specs))[::-1]
    ax_des.axvline(0.0, color="0.35", linewidth=0.95, linestyle="--", zorder=2)

    x_sep = 8.4
    x_pipe = 14.0
    x_limit = 19.6

    for y_pos, (col, label, scale, fmt, note) in zip(ys, design_specs, strict=True):
        v_p0 = float(r_p0[col]) * scale
        v_pas = float(r_pas[col]) * scale
        pct = 100.0 * (v_pas - v_p0) / v_p0

        ax_des.plot([0.0, pct], [y_pos, y_pos], color=MODELS["PAS_prime"]["color"], linewidth=2.2, zorder=3)
        ax_des.scatter(0.0, y_pos, color=MODELS["P0"]["color"], marker="o", s=44, edgecolor="white", lw=0.6, zorder=4)
        ax_des.scatter(pct, y_pos, color=MODELS["PAS_prime"]["color"], marker="s", s=46, edgecolor="white", lw=0.6, zorder=5)

        if abs(pct) >= 0.4:
            ha = "right" if pct < 0 else "left"
            dx = -0.65 if pct < 0 else 0.65
            ax_des.text(
                pct + dx,
                y_pos,
                f"{fmt_signed(pct, 1)}%",
                ha=ha,
                va="center",
                fontsize=7.6,
                color=MODELS["PAS_prime"]["dark"],
                fontweight="bold",
            )
        else:
            ax_des.text(
                -0.8,
                y_pos,
                "0.0%",
                ha="right",
                va="center",
                fontsize=7.4,
                color="0.38",
            )

        # Cleanly aligned right/left numeric table columns
        ax_des.text(x_pipe - 0.65, y_pos, format(v_p0, fmt), ha="right", va="center", fontsize=7.8, color=MODELS["P0"]["dark"])
        ax_des.text(x_pipe, y_pos, "|", ha="center", va="center", fontsize=7.8, color="0.65")
        ax_des.text(x_pipe + 0.65, y_pos, format(v_pas, fmt), ha="left", va="center", fontsize=7.8, color=MODELS["PAS_prime"]["dark"])
        if note:
            ax_des.text(x_limit, y_pos, note, ha="left", va="center", fontsize=7.1, color="0.35", style="italic")

    ax_des.text(x_pipe - 0.65, len(design_specs) - 0.12, "P0", ha="right", va="bottom",
                fontsize=7.9, fontweight="bold", color=MODELS["P0"]["dark"])
    ax_des.text(x_pipe, len(design_specs) - 0.12, "|", ha="center", va="bottom",
                fontsize=7.9, color="0.65")
    ax_des.text(x_pipe + 0.65, len(design_specs) - 0.12, "PAS′", ha="left", va="bottom",
                fontsize=7.9, fontweight="bold", color=MODELS["PAS_prime"]["dark"])
    ax_des.text(x_limit, len(design_specs) - 0.12, "Active limit", ha="left", va="bottom",
                fontsize=7.5, fontweight="bold", color="0.35")
    ax_des.axvline(x_sep, color="0.82", linewidth=0.75, zorder=1)

    ax_des.set_yticks(ys)
    ax_des.set_yticklabels([label for _, label, *_ in design_specs], fontsize=8.4)
    ax_des.set_xlim(-16.0, 28.4)
    ax_des.set_xticks([-12, -8, -4, 0, 4])
    ax_des.set_ylim(-0.65, len(design_specs) + 0.18)
    # Center x-label under the plotted shift region (-16 to +8.4)
    ax_des.set_xlabel("PAS′ shift relative to P0 (%)", x=0.28)
    ax_des.set_title("(a) Optimal Stage 3 design (P0 vs. PAS′)", loc="left", fontweight="bold", pad=8)
    style_axis(ax_des, grid_axis="x")
    ax_des.axvspan(x_sep, 28.4, facecolor="white", zorder=0.5)

    # --- Panel (b): Active axial flooding & temperature profiles (2x2) ---
    ax_fa = fig.add_subplot(right_gs[0, 0])
    ax_fs = fig.add_subplot(right_gs[0, 1], sharey=ax_fa)
    ax_ta = fig.add_subplot(right_gs[1, 0], sharex=ax_fa)
    ax_ts = fig.add_subplot(right_gs[1, 1], sharex=ax_fs)

    for model, att in (("P0", att_p0), ("PAS_prime", att_pas)):
        st = MODELS[model]
        obs = att["observables"]
        ha = float(obs["absorber_height_m"])
        hs = float(obs["stripper_height_m"])
        fa = obs["absorber_flooding_fraction"]
        fs = obs["stripper_flooding_fraction"]
        za = cosine_grid(ha, len(fa))
        zs = cosine_grid(hs, len(fs))

        ax_fa.plot(za, fa, st["line"], color=st["color"], lw=1.9, label=st["label"], zorder=4)
        ax_fs.plot(zs, fs, st["line"], color=st["color"], lw=1.9, label=st["label"], zorder=4)
        ax_fs.scatter(zs[-1], fs[-1], color=st["color"], marker=st["marker"], s=28, zorder=5)

        ax_ta.plot(za, obs["absorber_liquid_temperature_k"], st["line"], color=st["color"], lw=1.9, zorder=4)
        ax_ta.plot(za, obs["absorber_vapor_temperature_k"], st["line"], color=st["color"], alpha=0.58,
                   marker="+", markersize=3.5, lw=0.95, zorder=3)
        ax_ts.plot(zs, obs["stripper_liquid_temperature_k"], st["line"], color=st["color"], lw=1.9, zorder=4)
        ax_ts.plot(zs, obs["stripper_vapor_temperature_k"], st["line"], color=st["color"], alpha=0.58,
                   marker="+", markersize=3.5, lw=0.95, zorder=3)

    for ax in (ax_fa, ax_fs):
        ax.axhline(flood_cap, color="0.22", linestyle=":", linewidth=1.1, zorder=2)
        ax.scatter(0.0, flood_cap, color="0.15", marker="o", s=24, zorder=6)
        style_axis(ax, grid_axis="both")
        ax.tick_params(labelbottom=False)

    ax_fa.set_ylim(0.58, 0.835)
    ax_fa.set_xlim(-0.35, 8.45)
    ax_fs.set_xlim(-0.55, 13.1)
    ax_fa.set_ylabel("Flooding fraction, $f_{\\mathrm{flood}}$")
    ax_fa.set_title("(b) Absorber profiles", loc="left", fontweight="bold", pad=8)
    ax_fs.set_title("Stripper profiles", loc="left", fontweight="bold", pad=8)
    ax_fa.text(4.2, flood_cap + 0.008, f"Flooding cap ({flood_cap:.2f}) active at $z=0$",
               ha="center", va="bottom", fontsize=7.4, color="0.22")
    ax_fs.text(6.3, flood_cap + 0.008, f"Cap ({flood_cap:.2f}) active at $z=0$",
               ha="center", va="bottom", fontsize=7.4, color="0.22")
    ax_fs.tick_params(labelleft=False)
    ax_fa.legend(frameon=False, fontsize=8.0, loc="lower left")

    hs_p0 = float(att_p0["observables"]["stripper_height_m"])
    hs_pas = float(att_pas["observables"]["stripper_height_m"])
    ax_fs.annotate(
        f"PAS′\n{hs_pas:.1f} m",
        xy=(hs_pas, att_pas["observables"]["stripper_flooding_fraction"][-1]),
        xytext=(hs_pas - 2.3, 0.605),
        fontsize=7.3,
        color=MODELS["PAS_prime"]["dark"],
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "-", "color": MODELS["PAS_prime"]["color"], "lw": 0.75},
    )
    ax_fs.annotate(
        f"P0\n{hs_p0:.1f} m",
        xy=(hs_p0, att_p0["observables"]["stripper_flooding_fraction"][-1]),
        xytext=(hs_p0 - 0.5, 0.675),
        fontsize=7.3,
        color=MODELS["P0"]["dark"],
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": MODELS["P0"]["color"], "lw": 0.75},
    )

    ax_ts.axhline(t_ceil, color="0.22", linestyle=":", linewidth=1.1, zorder=2)
    ax_ts.scatter(0.0, t_ceil, color="0.15", marker="o", s=24, zorder=6)
    ax_ts.text(
        6.5,
        t_ceil + 0.45,
        f"Ceiling ({t_ceil:.3f} K) active at $z=0$",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="0.22",
    )
    ax_ta.set_ylim(309.5, 336.0)
    ax_ts.set_ylim(373.0, 396.5)
    ax_ta.set_xlabel("Absorber height above bottom, $z$ (m)")
    ax_ts.set_xlabel("Stripper height above bottom, $z$ (m)")
    ax_ta.set_ylabel("Temperature (K)")
    ax_ta.plot([], [], color="0.25", lw=1.9, label="Liquid $T_L$")
    ax_ta.plot([], [], color="0.35", lw=0.95, marker="+", markersize=4, label="Vapor $T_V$")
    ax_ta.legend(frameon=False, fontsize=7.8, loc="upper left")
    style_axis(ax_ta, grid_axis="both")
    style_axis(ax_ts, grid_axis="both")

    # --- Panel (c): Asymmetric P0 <-> PAS' hardware transfer regret ---
    ax_reg = fig.add_subplot(left_gs[1, 0])

    ax_reg.axvspan(flood_cap, 0.862, facecolor="#f4e6e6", hatch="///", edgecolor="#d4b4b4", linewidth=0.0, zorder=0.5)
    ax_reg.axvline(flood_cap, color="0.20", linestyle="--", linewidth=1.15, zorder=2)

    ax_reg.scatter(flood_cap, 0.0, color=MODELS["P0"]["color"], marker="o", s=64, edgecolor="white", lw=0.8, zorder=5)
    ax_reg.scatter(flood_cap, 0.0, color=MODELS["PAS_prime"]["color"], marker="s", s=32, edgecolor="white", lw=0.6, zorder=6)

    pas_tr_row = regret_rows["PAS_prime_stage3_transfer_regret"]
    pas_tr_regret = float(pas_tr_row["delta_c_cap_usd_per_t"])
    pas_tr_flood = max(
        max(att_tr_pas["observables"]["absorber_flooding_fraction"]),
        max(att_tr_pas["observables"]["stripper_flooding_fraction"]),
    )
    ax_reg.scatter(
        pas_tr_flood,
        pas_tr_regret,
        color=MODELS["PAS_prime"]["color"],
        marker="s",
        s=76,
        edgecolor="white",
        linewidth=0.9,
        zorder=6,
    )

    p0_base_cost = float(r_p0["c_cap_usd_per_t"])
    minimax_cost = float(minimax_json["c_cap_usd_per_t"])
    minimax_delta = minimax_cost - p0_base_cost
    ax_reg.scatter(
        minimax_flood_peak,
        minimax_delta,
        facecolors="white",
        edgecolors=MODELS["P0"]["color"],
        marker="o",
        s=84,
        linewidth=1.8,
        zorder=6,
    )
    ax_reg.scatter(
        minimax_flood_peak,
        minimax_delta,
        color=MODELS["P0"]["color"],
        marker="x",
        s=38,
        linewidth=1.4,
        zorder=7,
    )

    ax_reg.annotate(
        "",
        xy=(minimax_flood_peak - 0.002, minimax_delta),
        xytext=(flood_cap + 0.001, minimax_delta),
        arrowprops={"arrowstyle": "<->", "color": MODELS["P0"]["dark"], "lw": 1.1},
        zorder=5,
    )
    ax_reg.text(
        0.5 * (flood_cap + minimax_flood_peak),
        minimax_delta + 0.012,
        f"+{minimax_flood_peak - flood_cap:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=MODELS["P0"]["dark"],
    )

    ax_reg.text(0.761, 0.234, "Feasible ($f_{\\mathrm{flood}} \\leq 0.80$)", ha="left", va="top",
                fontsize=7.8, fontweight="bold", color="#1b5e20")
    ax_reg.text(0.858, 0.234, "Cap exceeded\n($f_{\\mathrm{flood}} > 0.80$)", ha="right", va="top",
                fontsize=7.8, fontweight="bold", color="#8c2d19")

    ax_reg.annotate(
        f"PAS′ on P0 hardware\nFeasible: {fmt_signed(pas_tr_regret, 3)} USD/t\n"
        f"(peak $f_{{\\mathrm{{flood}}}}$ = {pas_tr_flood:.3f})",
        xy=(pas_tr_flood, pas_tr_regret),
        xytext=(0.758, 0.135),
        fontsize=7.6,
        color=MODELS["PAS_prime"]["dark"],
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": MODELS["PAS_prime"]["color"], "lw": 0.75},
        arrowprops={"arrowstyle": "-|>", "color": MODELS["PAS_prime"]["color"], "lw": 1.0},
        zorder=7,
    )
    ax_reg.annotate(
        f"P0 on PAS′ hardware\nLocal flashing min. {minimax_flood_peak:.4f} > {flood_cap:.2f}\n"
        f"Transfer regret unresolved\n"
        f"Relaxed diag.: {minimax_cost:.2f} USD/t",
        xy=(minimax_flood_peak, minimax_delta - 0.008),
        xytext=(0.805, 0.068),
        fontsize=7.0,
        color=MODELS["P0"]["dark"],
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": MODELS["P0"]["color"], "lw": 0.75, "ls": "--"},
        arrowprops={"arrowstyle": "-|>", "color": MODELS["P0"]["color"], "lw": 1.0},
        zorder=7,
    )
    ax_reg.annotate(
        "Native optima\n(P0 & PAS′, Δ = 0)",
        xy=(flood_cap - 0.001, 0.0),
        xytext=(0.761, 0.012),
        fontsize=7.4,
        color="0.28",
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.75},
    )

    ax_reg.set_xlim(0.755, 0.861)
    ax_reg.set_ylim(-0.022, 0.250)
    ax_reg.set_xlabel("Peak column flooding fraction, $\\max\\,f_{\\mathrm{flood}}$")
    ax_reg.set_ylabel("Cost shift vs. native opt.\n(2018 USD/t CO₂)")
    ax_reg.set_title("(c) Asymmetric hardware transfer regret (P0 ↔ PAS′)", loc="left", fontweight="bold", pad=8)
    style_axis(ax_reg, grid_axis="both")

    save_figure(fig, "optimal_design_and_regret", output)


def plot_sensitivity_and_ceiling(output) -> None:
    """Figure 3: Sensitivity tornado and reboiler temperature ceiling response."""
    rows = read_csv("sensitivity_summary")
    by_key = {(r["model"], r["case"]): r for r in rows}
    baselines = {
        (r["model"], r["parameter"]): r["parameter_value"]
        for r in rows
        if r["case"] == "stage3_start_high"
    }

    for key in by_key:
        assert by_key[key]["accepted"] == "True"

    fig = plt.figure(figsize=(11.6, 5.1), layout="constrained")
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.09)
    ax_tor = fig.add_subplot(gs[0, 0])
    ax_ceil = fig.add_subplot(gs[0, 1])

    # --- Panel (a): Paired tornado bars ---
    categories = [
        ("LP steam price\n(3 / 10 USD/GJ)", "steam_3", "steam_10", None),
        ("Fixed charge factor\n(FCF 0.10 / 0.13)", None, "fcf_0p13", "fcf_0p10"),
        ("System boundary\n(+comp. & drying)", None, "compression_drying", None),
        ("MEA makeup loss\n(0.5 / 3.0 kg/t)", "mea_0p5", "mea_3p0", None),
        ("Flooding cap\n($f_{\\mathrm{flood}} \\leq 0.70$)", None, "flood_0p70", None),
    ]

    ys = np.arange(len(categories))[::-1]
    bar_h = 0.31
    model_offsets = {"P0": 0.17, "PAS_prime": -0.17}
    hatches = {"P0": "", "PAS_prime": "///"}

    ax_tor.axvline(0.0, color="0.25", linewidth=1.0, zorder=3)

    for y_pos, (_, low_case, high_case, mid_case) in zip(ys, categories, strict=True):
        for model in ("P0", "PAS_prime"):
            st = MODELS[model]
            y = y_pos + model_offsets[model]
            if low_case is not None:
                v_low = float(by_key[(model, low_case)]["delta_c_cap_usd_per_t"])
                ax_tor.barh(
                    y,
                    v_low,
                    height=bar_h,
                    color=st["color"],
                    alpha=0.88 if model == "P0" else 0.78,
                    hatch=hatches[model],
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )
                ax_tor.text(
                    v_low - 0.35,
                    y,
                    fmt_signed(v_low, 2),
                    ha="right",
                    va="center",
                    fontsize=7.6,
                    color=st["dark"],
                    fontweight="bold",
                )
            if high_case is not None:
                v_high = float(by_key[(model, high_case)]["delta_c_cap_usd_per_t"])
                ax_tor.barh(
                    y,
                    v_high,
                    height=bar_h,
                    color=st["color"],
                    alpha=0.88 if model == "P0" else 0.78,
                    hatch=hatches[model],
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )
                ax_tor.text(
                    v_high + 0.35,
                    y,
                    fmt_signed(v_high, 2),
                    ha="left",
                    va="center",
                    fontsize=7.6,
                    color=st["dark"],
                    fontweight="bold",
                )
            if mid_case is not None:
                v_mid = float(by_key[(model, mid_case)]["delta_c_cap_usd_per_t"])
                ax_tor.plot(
                    [v_mid, v_mid],
                    [y - bar_h * 0.48, y + bar_h * 0.48],
                    color="white",
                    linewidth=1.8,
                    zorder=5,
                )
        if mid_case is not None:
            v_mid_p0 = float(by_key[("P0", mid_case)]["delta_c_cap_usd_per_t"])
            v_mid_pas = float(by_key[("PAS_prime", mid_case)]["delta_c_cap_usd_per_t"])
            ax_tor.text(
                0.5 * (v_mid_p0 + v_mid_pas),
                y_pos + model_offsets["P0"] + bar_h * 0.60,
                f"FCF = 0.10: +{v_mid_p0:.2f} / +{v_mid_pas:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="0.28",
            )

    tor_handles = [
        mpatches.Patch(facecolor=MODELS["P0"]["color"], alpha=0.88, edgecolor="white", label=MODELS["P0"]["label"]),
        mpatches.Patch(
            facecolor=MODELS["PAS_prime"]["color"],
            alpha=0.78,
            hatch="///",
            edgecolor="white",
            label=MODELS["PAS_prime"]["label"],
        ),
    ]
    ax_tor.legend(handles=tor_handles, frameon=False, fontsize=8.4, loc="lower left", bbox_to_anchor=(0.01, 0.02))

    base_p0 = float(by_key[("P0", "stage3_start_high")]["c_cap_usd_per_t"])
    base_pas = float(by_key[("PAS_prime", "stage3_start_high")]["c_cap_usd_per_t"])
    base_note = (
        f"Base: {base_p0:.2f} (P0), {base_pas:.2f} USD/t (PAS′)\n"
        f"{float(baselines[('P0', 'steam_usd_gj')]):.0f} USD/GJ, FCF {float(baselines[('P0', 'fcf')]):.4f}, "
        f"{float(baselines[('P0', 'mea_kg_t_co2')]):.1f} kg/t, $f_{{\\mathrm{{flood}}}} \\leq {float(baselines[('P0', 'f_flood_max')]):.2f}$"
    )
    ax_tor.text(
        0.985,
        0.04,
        base_note,
        transform=ax_tor.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="0.28",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#f7f7f7", "edgecolor": "0.80", "linewidth": 0.7},
    )

    ax_tor.set_yticks(ys)
    ax_tor.set_yticklabels([c[0] for c in categories], fontsize=8.4)
    ax_tor.set_xlim(-14.6, 19.0)
    ax_tor.set_ylim(-0.62, len(categories) - 0.35)
    ax_tor.set_xlabel("Capture cost shift, $\\Delta C_{\\mathrm{cap}}$ (2018 USD/t CO₂)")
    ax_tor.set_title("(a) Economic & boundary sensitivities", loc="left", fontweight="bold", pad=10)
    style_axis(ax_tor, grid_axis="x")

    # --- Panel (b): Reboiler temperature ceiling response & shadow prices ---
    ceiling_cases = ("t_reb_383p15", "t_reb_388p15", "stage3_start_high")
    t_base = float(baselines[("P0", "t_reb_max_k")])

    ax_ceil.axvline(t_base, color="0.32", linestyle=":", linewidth=1.1, zorder=2)

    for model in ("P0", "PAS_prime"):
        st = MODELS[model]
        t_vals = []
        c_vals = []
        k_slopes = []
        common_sens = None
        for case_key in ceiling_cases:
            row = by_key[(model, case_key)]
            t_k = t_base if case_key == "stage3_start_high" else float(row["parameter_value"])
            c_val = float(row["c_cap_usd_per_t"])
            t_vals.append(t_k)
            c_vals.append(c_val)
            k_str = row["kettle_only_relaxation_usd_per_t_k"]
            k_slopes.append(float(k_str) if k_str else None)
            if row["common_ceiling_usd_per_t_k"]:
                common_sens = float(row["common_ceiling_usd_per_t_k"])

        assert common_sens is not None
        ax_ceil.plot(
            t_vals,
            c_vals,
            linestyle=st["line"],
            color=st["color"],
            marker=st["marker"],
            markersize=6.8,
            linewidth=1.8,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=st["label"],
            zorder=4,
        )

        is_p0 = model == "P0"
        for idx, (t_k, c_val, slope) in enumerate(zip(t_vals, c_vals, k_slopes, strict=True)):
            if slope is not None:
                dt = 1.1
                ax_ceil.plot(
                    [t_k - dt, t_k + dt],
                    [c_val - slope * dt, c_val + slope * dt],
                    color=st["dark"],
                    linewidth=1.4,
                    zorder=5,
                )
                if is_p0:
                    # Place strictly above descending P0 curve with generous separation
                    if idx == 0:
                        ax_ceil.annotate(
                            f"{c_val:.2f} USD/t\n({fmt_signed(slope, 3)} USD/t·K)",
                            xy=(t_k, c_val),
                            xytext=(5, 11),
                            textcoords="offset points",
                            ha="left",
                            va="bottom",
                            fontsize=7.2,
                            color=st["dark"],
                            fontweight="bold",
                            linespacing=1.15,
                        )
                    else:
                        ax_ceil.annotate(
                            f"{c_val:.2f} USD/t\n({fmt_signed(slope, 3)} USD/t·K)",
                            xy=(t_k, c_val),
                            xytext=(t_k + 0.1, c_val + 0.62),
                            ha="left",
                            va="bottom",
                            fontsize=7.2,
                            color=st["dark"],
                            fontweight="bold",
                            linespacing=1.15,
                            arrowprops={"arrowstyle": "-", "color": st["color"], "lw": 0.75},
                        )
                else:
                    # Place strictly below-left in open space below descending PAS' curve
                    if idx == 0:
                        ax_ceil.annotate(
                            f"{c_val:.2f} USD/t\n({fmt_signed(slope, 3)} USD/t·K)",
                            xy=(t_k, c_val),
                            xytext=(t_k - 1.55, c_val - 0.72),
                            ha="left",
                            va="top",
                            fontsize=7.2,
                            color=st["dark"],
                            fontweight="bold",
                            linespacing=1.15,
                            arrowprops={"arrowstyle": "-", "color": st["color"], "lw": 0.75},
                        )
                    else:
                        ax_ceil.annotate(
                            f"{c_val:.2f} USD/t\n({fmt_signed(slope, 3)} USD/t·K)",
                            xy=(t_k, c_val),
                            xytext=(-6, -15),
                            textcoords="offset points",
                            ha="right",
                            va="top",
                            fontsize=7.2,
                            color=st["dark"],
                            fontweight="bold",
                            linespacing=1.15,
                        )
            else:
                dt = 1.45
                ax_ceil.plot(
                    [t_k - dt, t_k],
                    [c_val + common_sens * dt, c_val],
                    color=st["dark"],
                    linewidth=1.55,
                    zorder=5,
                )
                if is_p0:
                    ax_ceil.annotate(
                        f"{c_val:.2f} USD/t\ntighten: +{common_sens:.3f} USD/t·K",
                        xy=(t_k, c_val),
                        xytext=(t_k - 0.18, c_val + 0.90),
                        ha="right",
                        va="bottom",
                        fontsize=7.2,
                        color=st["dark"],
                        fontweight="bold",
                        linespacing=1.15,
                        arrowprops={"arrowstyle": "-", "color": st["color"], "lw": 0.75},
                    )
                else:
                    ax_ceil.annotate(
                        f"{c_val:.2f} USD/t\ntighten: +{common_sens:.3f} USD/t·K",
                        xy=(t_k, c_val),
                        xytext=(t_k - 0.25, c_val - 0.22),
                        ha="right",
                        va="top",
                        fontsize=7.2,
                        color=st["dark"],
                        fontweight="bold",
                        linespacing=1.15,
                        arrowprops={"arrowstyle": "-", "color": st["color"], "lw": 0.75},
                    )

    t_ticks = [
        float(by_key[("P0", "t_reb_383p15")]["parameter_value"]),
        float(by_key[("P0", "t_reb_388p15")]["parameter_value"]),
        t_base,
    ]
    ax_ceil.set_xticks(t_ticks)
    ax_ceil.set_xticklabels(
        [f"{t:.2f}\n({t - 273.15:.0f} °C)" if t < 393.0 else f"{t:.3f}\n(120 °C)" for t in t_ticks],
        fontsize=8.3,
    )
    ax_ceil.set_xlim(381.1, 394.4)
    ax_ceil.set_ylim(45.55, 51.0)
    ax_ceil.set_xlabel("Reboiler temperature ceiling, $T_{\\mathrm{reb,max}}$ (K)")
    ax_ceil.set_ylabel("Optimal capture cost, $C_{\\mathrm{cap}}^*$ (2018 USD/t CO₂)")
    ax_ceil.set_title("(b) Reboiler temperature ceiling & shadow prices", loc="left", fontweight="bold", pad=10)
    ax_ceil.legend(frameon=False, fontsize=8.3, loc="upper right", bbox_to_anchor=(0.86, 0.99))

    ax_ceil.text(
        0.03,
        0.03,
        "Short tangents: exact KKT shadow prices\n"
        "• 383.15, 388.15 K: kettle-only relaxation ($dC_{\\mathrm{cap}}^*/dT_{\\mathrm{max}}$)\n"
        "• 393.149 K: common-ceiling tightening (kettle + bottom vapor)",
        transform=ax_ceil.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        linespacing=1.32,
        color="0.28",
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#f7f7f7", "edgecolor": "0.78", "linewidth": 0.7},
    )
    style_axis(ax_ceil, grid_axis="both")

    save_figure(fig, "sensitivity_tornado_and_ceiling", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.4,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    plot_cost_breakdown(output)
    plot_optimal_design_and_regret(output)
    plot_sensitivity_and_ceiling(output)


if __name__ == "__main__":
    main()
