"""Plot the retained axial temperature profiles and Morgan's 12 temperature taps."""
import matplotlib.pyplot as plt

from summarize import STUDY, TAP_R, TAP_C, load, profile

fig, axes = plt.subplots(1, 3, figsize=(13, 4.25), sharex=True, sharey=True, layout="constrained")
groups = [
    ("K6", [("K6_17", "Reduced, α = 0.347"), ("K6-corrected_17", "Reduced, α = 0.365"),
            ("K6_17_species", "Species film, α = 0.347")]),
    ("K9", [("K9_17", "IC1 upper"), ("K9-swap_17", "IC2 upper"), ("K9-full_17", "Full draw")]),
    ("3A", [("3A_33", "40.0 °C return"), ("3A-hot_33", "43.4 °C return")])]
for ax, (case, runs) in zip(axes, groups, strict=True):
    for (label, legend), color, style in zip(runs, ("#2166ac", "#b44b0a", "#4c7462"), ("-", "--", "-.")):
        paths = sorted((STUDY / "attempts" / label).glob("attempt.json*"))
        a = load(paths[0])
        if a["physical_acceptance"] != "accepted":
            continue
        z, u = profile(a)
        ax.plot(z, u[4]-273.15, label=legend, color=color, ls=style, lw=1.8)
    if case == "3A":
        ax.scatter(18*(1-TAP_R), TAP_C, color="black", marker="o", s=21, label="Morgan 2020 taps", zorder=5)
    ax.set(title=case, xlabel="Height above bottom (m)", xticks=[0, 3, 6, 9, 12, 15, 18], xlim=(-.3, 18.3))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
axes[0].set_ylabel("Liquid temperature (°C)")
fig.savefig(STUDY / "profiles.png", dpi=180)
