import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plot_common import (
    read_json, savefig, model_label, category, CATEGORY_COLORS, CATEGORY_MARKERS, DATA_DIR,
)


def fig_label_distribution_shift():
    import os
    real = pd.read_csv(os.path.join(DATA_DIR, "real_co2_dataset.csv"))
    sim = pd.read_csv(os.path.join(DATA_DIR, "simulated_hmof_co2_dataset.csv"))
    real_y = real["co2_uptake_0p15bar_mmol_g"].values
    sim_y = sim["co2_uptake_0p15bar_mmol_g"].values

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    bins = np.linspace(0, 6, 40)
    h1 = ax.hist(sim_y, bins=bins, density=True, alpha=0.55, color="#8da0cb", label=f"Simulated (n={len(sim_y):,})")
    h2 = ax.hist(real_y, bins=bins, density=True, alpha=0.65, color="#fc8d62", label=f"Real (n={len(real_y)})")
    ax.axvline(np.median(sim_y), color="#4a5a8a", linestyle="--", linewidth=1.3)
    ax.axvline(np.median(real_y), color="#b35828", linestyle="--", linewidth=1.3)
    ax.set_xlabel("CO$_2$ uptake at 0.15 bar (mmol/g)")
    ax.set_ylabel("Density")

    ax = axes[1]
    sim_sorted = np.sort(sim_y)
    real_sorted = np.sort(real_y)
    ax.plot(sim_sorted, np.linspace(0, 1, len(sim_sorted)), color="#8da0cb", label="Simulated")
    ax.plot(real_sorted, np.linspace(0, 1, len(real_sorted)), color="#fc8d62", label="Real")
    ax.set_xlim(0, 6)
    ax.set_xlabel("CO$_2$ uptake at 0.15 bar (mmol/g)")
    ax.set_ylabel("Cumulative fraction")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.08), ncol=2)
    fig.tight_layout()
    savefig(fig, "fig14_label_distribution_shift.png")

    print(f"Sim: mean={sim_y.mean():.3f} median={np.median(sim_y):.3f}")
    print(f"Real: mean={real_y.mean():.3f} median={np.median(real_y):.3f}")


def fig_fewshot_calibration_curve():
    d = read_json("fewshot_calibration_results.json")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(d)))
    YMIN = -3.0
    for (mname, c), color in zip(d.items(), colors):
        ns = sorted(int(k) for k in c["by_n_calibration"].keys())
        med = np.array([c["by_n_calibration"][str(n)]["median_R2"] for n in ns])
        p25 = np.clip([c["by_n_calibration"][str(n)]["p25"] for n in ns], YMIN, None)
        p75 = [c["by_n_calibration"][str(n)]["p75"] for n in ns]
        med_clipped = np.clip(med, YMIN, None)
        ax.plot(ns, med_clipped, marker="o", color=color, label=model_label(mname), linewidth=1.6)
        ax.fill_between(ns, p25, p75, color=color, alpha=0.12)
        stagger = 0
        for n, m in zip(ns, med):
            if m < YMIN:
                ax.annotate(f"{m:.1f}", (n, YMIN), textcoords="offset points",
                            xytext=(0, -10 - 9 * stagger), ha="center", fontsize=7, color=color)
                stagger += 1
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.set_ylim(YMIN - 0.3, 0.4)
    ax.set_xlabel("Number of real materials used for affine calibration")
    ax.set_ylabel("Zero-shot $R^2$ on remaining real materials\n(median of 300 random calibration-set draws;\nvalues below $-3$ truncated, true value annotated)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    savefig(fig, "fig15_fewshot_calibration_curve.png")


def fig_taylor_diagram():
    bench = read_json("cross_database_benchmark_results.json")
    y_true = np.array(bench["real_y_true"], dtype=float)
    std_ref = np.std(y_true)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, polar=True)
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)

    corr_ticks = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]
    ax.set_xticks([np.arccos(c) for c in corr_ticks])
    ax.set_xticklabels([str(c) for c in corr_ticks])
    ax.set_xlabel("Correlation", labelpad=10)

    RMAX = 3.0
    handled = set()
    offscale_count = 0
    offscale_labels = []
    for mname, mres in bench["models"].items():
        pred = np.array(mres["zero_shot_predictions"], dtype=float)
        corr = np.corrcoef(y_true, pred)[0, 1]
        std_pred = np.std(pred)
        theta = np.arccos(np.clip(corr, -1, 1))
        r = std_pred / std_ref
        cat = category(mname)
        lbl = cat if cat not in handled else None
        handled.add(cat)
        r_plot = min(r, RMAX)
        ax.scatter(theta, r_plot, color=CATEGORY_COLORS.get(cat, "gray"),
                   marker=CATEGORY_MARKERS.get(cat, "o"), s=70, edgecolor="black",
                   linewidth=0.4, label=lbl, zorder=3)
        if r > RMAX:
            offscale_labels.append(f"{model_label(mname)}: true $\\sigma_{{norm}}$={r:.1f}")
            offscale_count += 1

    if offscale_labels:
        ax.text(1.02, 0.02, "Off-scale (>3):\n" + "\n".join(offscale_labels),
                transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")

    ax.scatter(0, 1, marker="*", s=220, color="black", zorder=4, label="Observed (real)")
    ax.set_rlim(0, RMAX)
    ax.set_ylabel("Normalized standard deviation\n(values $>3$ truncated, true value annotated)", labelpad=30)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    savefig(fig, "fig16_taylor_diagram.png")


def fig_rank_correlation_heatmap():
    d = read_json("posthoc_extended_results.json")["cross_model_rank_correlation"]
    models = d["model_order"]
    mat = np.array(d["matrix"])
    labels = [model_label(m) for m in models]

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(models)))
    ax.set_yticks(range(len(models)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman rank correlation of zero-shot predictions")
    fig.tight_layout()
    savefig(fig, "SI_fig3_rank_correlation_heatmap.png")


if __name__ == "__main__":
    fig_label_distribution_shift()
    fig_fewshot_calibration_curve()
    fig_taylor_diagram()
    fig_rank_correlation_heatmap()
