import json

import matplotlib.pyplot as plt

from plot_common import read_json, savefig


def main():
    gp = read_json("gp_calibration_results.json")
    posthoc = read_json("posthoc_extended_results.json")
    conformal = posthoc["conformal_coverage"]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1, label="Perfect calibration")

    gp_nominal = [c["nominal"] for c in gp["coverage"]]
    gp_empirical = [c["empirical"] for c in gp["coverage"]]
    ax.plot(gp_nominal, gp_empirical, "o-", color="#4393c3", label="GaussianProcess (native std)", linewidth=2)

    colors = {"AdaBoost": "#d6604d", "RandomForest": "#2166ac"}
    for mname, color in colors.items():
        levels = conformal[mname]
        nominal = [v["nominal"] for v in levels.values()]
        empirical = [v["empirical_coverage"] for v in levels.values()]
        order = sorted(range(len(nominal)), key=lambda i: nominal[i])
        nominal = [nominal[i] for i in order]
        empirical = [empirical[i] for i in order]
        ax.plot(nominal, empirical, "s--", color=color, label=f"{mname} (split-conformal)", linewidth=2)

    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Nominal confidence level")
    ax.set_ylabel("Empirical coverage on the 43 real materials")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    savefig(fig, "SI_fig5_calibration_coverage.png")


if __name__ == "__main__":
    main()
