"""Plot the retained 3C CO2 starts and SRP-LG7 temperature refinement."""
import matplotlib.pyplot as plt
import numpy as np

from run_study import STARTS, STUDY, read


def main():
    srp_meshes = read(STUDY / "summary.json")["srp_mesh_attempts"]
    paired = all(srp_meshes)
    panels = 2 if paired else 1
    fig, axes = plt.subplots(1, panels, figsize=(4.1 * panels, 3.3), layout="constrained", squeeze=False)
    starts = axes[0, 0]
    attempts = {label: read(STUDY / "attempts" / label / "attempt.json") for label in STARTS}
    for label, caption, color, line in (
        ("3C-default", "Default and S0", "#666666", ":"),
        ("3C-S1", "S1", "#D55E00", "--"),
        ("3C-S2", "S2", "#009E73", "-."),
    ):
        attempt = attempts[label]
        z = np.asarray(attempt["native_profile"]["grid"])
        vapor_co2 = np.asarray(attempt["initial_profile"][2])
        starts.plot(z, 100 * (1 - vapor_co2 / vapor_co2[0]), color=color, ls=line, lw=1.7, label=caption)
    colors = ("#0072B2", "#D55E00")
    for index, label in enumerate(STARTS):
        profile = attempts[label]["native_profile"]
        vapor_co2 = np.asarray(profile["state_matrix"][2])
        starts.plot(profile["grid"], 100 * (1 - vapor_co2 / vapor_co2[0]), color=colors[0], lw=1.8,
                    label="Solved profiles" if index == 0 else None)
    starts.set(title="Case 3C", xlabel="Height above gas inlet (m)", ylabel="Vapor CO₂ removed (%)")
    starts.legend(frameon=False, fontsize=8)
    if paired:
        meshes = axes[0, 1]
        before, after = (read(STUDY / "attempts" / label / "attempt.json")["native_profile"] for label in srp_meshes)
        z = np.asarray(before["grid"])
        for index, (phase, marker) in enumerate((("Liquid", "o"), ("Vapor", "^"))):
            delta = np.asarray(after["state_matrix"])[4 + index, ::2] - np.asarray(before["state_matrix"])[4 + index]
            meshes.scatter(z, delta, color=colors[index], marker=marker, facecolors="none", s=22, label=phase)
        meshes.axhline(0., color="#888888", lw=0.8)
        meshes.set(title="SRP-LG7 mesh refinement", xlabel="Height above gas inlet (m)",
                   ylabel="65 minus 33 nodes (K)")
        meshes.legend(frameon=False, fontsize=8)
    for axis in axes[0]:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(STUDY / "profiles.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
