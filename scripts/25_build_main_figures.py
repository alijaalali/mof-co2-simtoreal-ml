"""Paper 39, script 25: build every main-text figure from the already-
computed, already-verified result JSONs on disk. No model is refit here
except the cone-figure script (24), which saves its own result file
consumed below."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (
    read_json, savefig, model_label, category, MODEL_CATEGORY,
    CATEGORY_COLORS, CATEGORY_MARKERS, panel_grid, FIGDIR,
)
import matplotlib.pyplot as plt
import numpy as np


def fig1_headline_collapse():
    bench = read_json("cross_database_benchmark_results.json")["models"]
    names = sorted(bench.keys(), key=lambda n: -bench[n]["zero_shot"]["R2"])
    id_r2 = [bench[n]["in_distribution"]["R2"] for n in names]
    zs_r2 = [max(bench[n]["zero_shot"]["R2"], -1.2) for n in names]  # clip display only
    zs_r2_true = [bench[n]["zero_shot"]["R2"] for n in names]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(names))
    w = 0.38
    colors = [CATEGORY_COLORS[category(n)] for n in names]
    ax.bar(x - w / 2, id_r2, width=w, color=colors, edgecolor="black", linewidth=0.5, label="In-distribution (5-fold CV)")
    ax.bar(x + w / 2, zs_r2, width=w, color=colors, edgecolor="black", linewidth=0.5, alpha=0.45, label="Zero-shot (43 real materials)")
    for i, (zt, zc) in enumerate(zip(zs_r2_true, zs_r2)):
        if zt < -1.2:
            ax.text(i + w / 2, -1.25, f"{zt:.0f}", ha="center", va="top", fontsize=7, rotation=90, color="#333333")
    ax.axhline(0, color="black", lw=0.8)
    extra = read_json("extra_diagnostics_results.json")
    naive_zs_r2 = extra["naive_baseline"]["zero_shot_R2"]
    ax.axhline(naive_zs_r2, color="#444444", lw=1.3, ls="--", zorder=0,
               label=f"Naive train-mean baseline, zero-shot ($R^2$={naive_zs_r2:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(n) for n in names], rotation=55, ha="right", fontsize=8.5)
    ax.set_ylabel("$R^2$")
    ax.set_ylim(-1.35, 0.35)
    ax.set_title("Every one of 24 model families collapses to negative zero-shot $R^2$\non the 43 real materials, despite positive in-distribution $R^2$ for most")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    savefig(fig, "fig1_headline_collapse.png")


def fig2_bias_variance():
    bv = read_json("bias_variance_results.json")
    names = list(bv.keys())
    fig, ax = plt.subplots(figsize=(9, 6.5))
    x = np.arange(len(names))
    w = 0.2
    id_bias = [bv[n]["in_distribution"]["bias_sq"] for n in names]
    id_var = [bv[n]["in_distribution"]["variance"] for n in names]
    zs_bias = [min(bv[n]["zero_shot"]["bias_sq"], 20) for n in names]
    zs_var = [min(bv[n]["zero_shot"]["variance"], 20) for n in names]
    ax.bar(x - 1.5 * w, id_bias, width=w, color="#2166ac", label="In-dist. bias$^2$")
    ax.bar(x - 0.5 * w, id_var, width=w, color="#67a9cf", label="In-dist. variance")
    ax.bar(x + 0.5 * w, zs_bias, width=w, color="#b2182b", label="Zero-shot bias$^2$")
    ax.bar(x + 1.5 * w, zs_var, width=w, color="#ef8a62", label="Zero-shot variance")
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(n) for n in names], rotation=30, ha="right")
    ax.set_ylabel("Mean-squared-error component (log1p-uptake space)")
    ax.set_title("The zero-shot failure is overwhelmingly bias, not variance\n(LinearRegression's true zero-shot bias$^2$=2503, variance=940 -- bars clipped at 20 for readability)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    savefig(fig, "fig2_bias_variance.png")


def fig3_learning_curve():
    lc = read_json("learning_curve_results.json")
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"RandomForest": "#e41a1c", "XGBoost": "#4daf4a", "Bagging": "#ff7f00"}
    for name, rows in lc.items():
        fracs = [r["n_train_rows"] for r in rows]
        zs = [r["zero_shot_R2"] for r in rows]
        ax.plot(fracs, zs, "o-", color=colors.get(name, "gray"), label=model_label(name), lw=2, ms=7)
    ax.set_xscale("log")
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Simulated training rows used (log scale)")
    ax.set_ylabel("Zero-shot $R^2$ (43 real materials)")
    ax.set_title("Zero-shot accuracy does not improve with up to 100$\\times$ more\nsimulated training data (1,101 to 110,121 rows)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    savefig(fig, "fig3_learning_curve.png")


def fig4_shap_summary():
    sh = read_json("shap_analysis_results.json")
    id_feats = sh["in_distribution_top_features"][:10]
    zs_feats = sh["zero_shot_top_features"][:10]

    def short(f):
        return f.replace("MagpieData ", "").replace("_", " ")

    fig = plt.figure(figsize=(11, 6))
    axes = panel_grid(fig, 2, hspace=0.6)
    for ax, feats, title in zip(
        axes, [id_feats, zs_feats],
        ["In-distribution (simulated hold-out), top 10 |SHAP|", "Zero-shot (43 real materials), top 10 |SHAP|"],
    ):
        names = [short(f["feature"]) for f in feats][::-1]
        vals = [f["mean_abs_shap"] for f in feats][::-1]
        ax.barh(names, vals, color="#4393c3", edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Mean |SHAP value|")
    fig.suptitle(f"8 of the top-10 features are identical between in-distribution and zero-shot\n(AdaBoost; n={sh['n_sim_explained']} simulated / {sh['n_real_explained']} real materials explained)", y=1.04)
    fig.tight_layout()
    savefig(fig, "fig4_shap_summary.png")


def fig5_feature_space():
    fs = read_json("feature_space_diagnostics.json")
    umap = fs["umap"]
    sim_xy = np.array(umap["sim_xy"])
    real_xy = np.array(umap["real_xy"])
    ad = fs["applicability_domain"]
    dists = np.array(ad["mean_knn5_distance"])

    fig = plt.figure(figsize=(12, 5.5))
    axes = panel_grid(fig, 2, hspace=0.8)
    ax = axes[0]
    ax.scatter(sim_xy[:, 0], sim_xy[:, 1], s=6, color="#bdbdbd", alpha=0.5, label=f"Simulated (hMOF, n={len(sim_xy)} subsample)")
    ax.scatter(real_xy[:, 0], real_xy[:, 1], s=40, color="#d73027", edgecolor="black", linewidth=0.4, label=f"Real (ISODB, n={len(real_xy)})")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("Composition-feature-space embedding")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    ax2 = axes[1]
    ax2.hist(np.clip(dists, 0, 30), bins=25, color="#4393c3", edgecolor="black")
    ax2.axvline(np.median(dists), color="#b2182b", ls="--", lw=2, label=f"median = {np.median(dists):.2f}")
    ax2.set_xlabel("Mean distance to 5 nearest simulated-training neighbors\n(clipped at 30; true max = %.0f)" % dists.max())
    ax2.set_ylabel("Number of real materials")
    ax2.set_title(f"Applicability-domain distance\n(MMD ratio to null = {fs['mmd']['ratio_to_null']:.1f}$\\times$)")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    savefig(fig, "fig5_feature_space.png")


def fig6_pareto():
    bench = read_json("cross_database_benchmark_results.json")["models"]
    names = list(bench.keys())
    times = [bench[n]["wall_time_s"] for n in names]
    r2 = [bench[n]["in_distribution"]["R2"] for n in names]
    cats = [category(n) for n in names]

    order = sorted(range(len(names)), key=lambda i: times[i])
    is_pareto = []
    best_so_far = -1e9
    for i in order:
        if r2[i] > best_so_far:
            is_pareto.append(True)
            best_so_far = r2[i]
        else:
            is_pareto.append(False)
    pareto_idx = [order[i] for i in range(len(order)) if is_pareto[i]]

    fig, ax = plt.subplots(figsize=(9, 7))
    xmin, xmax = min(times) * 0.6, max(times) * 1.6
    ymin, ymax = min(r2) - 0.1, max(r2) + 0.1
    ft = sorted([(times[i], r2[i]) for i in pareto_idx])
    fx = [xmin] + [t for t, _ in ft] + [xmax]
    fy = [ft[0][1]] + [v for _, v in ft] + [ft[-1][1]]
    ax.fill_between(fx, ymin, fy, step="post", color="#9ecae1", alpha=0.35, zorder=1, label="Achievable region (Pareto frontier)")
    ax.step(fx, fy, where="post", color="#2166ac", lw=2.0, zorder=2)
    ax.axhline(0, color="gray", lw=1.0, ls=":", zorder=1)
    for cat in set(cats):
        idx = [i for i in range(len(names)) if cats[i] == cat]
        ax.scatter([times[i] for i in idx], [r2[i] for i in idx], s=90,
                   marker=CATEGORY_MARKERS[cat], color=CATEGORY_COLORS[cat],
                   edgecolor="black", linewidth=0.8, zorder=3, label=cat)
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Training wall-clock time (seconds, log scale)")
    ax.set_ylabel("In-distribution $R^2$ (simulated 5-fold CV)")
    ax.set_title("Accuracy-vs-compute-cost Pareto frontier across all 24 model families\n(every model still collapses zero-shot regardless of position here)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    savefig(fig, "fig6_pareto_frontier.png")


HEADLINE_SUBSET = ["RandomForest", "ExtraTrees", "Bagging", "AdaBoost", "XGBoost"]


def fig7_noise_hp_sensitivity():
    noise = read_json("noise_robustness_results.json")
    hp = read_json("hyperparam_sensitivity_results.json")

    fig = plt.figure(figsize=(12, 5.5))
    axes = panel_grid(fig, 2, hspace=0.7)
    ax = axes[0]
    colors = {"RandomForest": "#e41a1c", "ExtraTrees": "#984ea3", "Bagging": "#ff7f00",
              "AdaBoost": "#377eb8", "XGBoost": "#4daf4a"}
    for name in HEADLINE_SUBSET:
        rows = noise[name]
        stds = [r["noise_std"] for r in rows]
        zs = [r["zero_shot_R2"] for r in rows]
        ax.plot(stds, zs, "o-", color=colors.get(name, "gray"), label=model_label(name), lw=2)
    ax.set_xlabel("Synthetic label-noise std. dev. added to training targets")
    ax.set_ylabel("Zero-shot $R^2$")
    ax.set_title("(a) Synthetic label noise does not explain the collapse\n(5 headline models; all 24 in Supporting Information Table 10)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    ax2 = axes[1]
    for name in HEADLINE_SUBSET:
        d = hp[name]
        xs = [pt["value"] for pt in d["grid"]]
        zs = [pt["zero_shot_R2"] for pt in d["grid"]]
        ax2.plot(xs, zs, "o-", color=colors.get(name, "gray"), label=model_label(name), lw=2)
    ax2.set_xlabel("Model capacity (number of estimators)")
    ax2.set_ylabel("Zero-shot $R^2$")
    ax2.set_title("(b) Hyperparameter/capacity tuning does not explain it either\n(5 headline models; 17 of 24 in Supporting Information Table 10)")
    ax2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    savefig(fig, "fig7_noise_hp_sensitivity.png")


def fig8_ad_error():
    ad = read_json("ad_error_correlation_results.json")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, name in zip(axes, ["RandomForest", "AdaBoost", "LinearRegression"]):
        d = ad[name]
        dist = np.array(d["per_material_distance"])
        err = np.array(d["per_material_abs_error"])
        err_disp = np.clip(err, 0, np.percentile(err, 95) if name != "LinearRegression" else 5)
        ax.scatter(dist, err_disp, s=30, color="#4393c3", edgecolor="black", linewidth=0.3)
        ax.set_xlabel("Mean distance to 5 nearest\nsim.-training neighbors")
        ax.set_ylabel("Absolute error (mmol/g)" + (", clipped at 5" if name == "LinearRegression" else ""))
        ax.set_title(f"{model_label(name)}\nPearson $r$ = {d['pearson_r_dist_vs_abs_error']:.3f}", fontsize=10.5)
    fig.suptitle("Feature-space distance is NOT a reliable error warning signal for the\nbest zero-shot model (AdaBoost, $r\\approx0.02$)", y=1.1)
    fig.tight_layout()
    savefig(fig, "fig8_ad_error_correlation.png")


def fig9_feature_sensitivity_cone():
    data_path = os.path.join(FIGDIR, "..", "data", "feature_sensitivity_cone_results.json")
    if not os.path.exists(data_path):
        print("  SKIP fig9: feature_sensitivity_cone_results.json not yet available")
        return
    res = read_json("feature_sensitivity_cone_results.json")

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def _cone(ax, x0, y0, z0, height, radius=0.32, n_theta=48, color="#4393c3", alpha=0.92, zorder=5):
        theta = np.linspace(0, 2 * np.pi, n_theta)
        xs = x0 + radius * np.cos(theta)
        ys = y0 + radius * np.sin(theta)
        apex = (x0, y0, z0 + height)
        side_faces = [[(xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0), apex] for i in range(n_theta - 1)]
        base_face = [(xs[i], ys[i], z0) for i in range(n_theta)]
        poly = Poly3DCollection(side_faces + [base_face], facecolor=color, edgecolor="#333333",
                                 linewidths=0.15, alpha=alpha, zorder=zorder)
        ax.add_collection3d(poly)

    model_name = "AdaBoost"
    d = res[model_name]
    feats = list(d["in_distribution_R2_drop"].keys())
    short = [f.replace("MagpieData ", "").replace("_", " ") for f in feats]

    fig = plt.figure(figsize=(10, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False

    xx, yy = np.meshgrid([-0.6, len(feats) - 0.4], [-0.6, 1.6])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="#dddddd", alpha=0.3, zorder=0)

    colors = {"in_distribution_R2_drop": "#2166ac", "zero_shot_R2_drop": "#b2182b"}
    y_pos = {"in_distribution_R2_drop": 0, "zero_shot_R2_drop": 1}
    for idx_type in ["in_distribution_R2_drop", "zero_shot_R2_drop"]:
        for xi, f in enumerate(feats):
            val = d[idx_type][f]
            _cone(ax, xi, y_pos[idx_type], 0.0, val, color=colors[idx_type])
            ax.text(xi, y_pos[idx_type], val + 0.003, f"{val:.3f}", fontsize=7,
                    ha="center", va="bottom", color="#111111", zorder=10)

    all_vals = [d[k][f] for k in ["in_distribution_R2_drop", "zero_shot_R2_drop"] for f in feats]
    zmin, zmax = min(0.0, min(all_vals)) - 0.02, max(0.0, max(all_vals)) + 0.02
    ax.set_xlim(-0.6, len(feats) - 0.4)
    ax.set_ylim(-0.6, 1.6)
    ax.set_zlim(zmin, zmax)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["In-distribution", "Zero-shot"])
    ax.set_zlabel("Permutation-importance $R^2$ drop")
    ax.set_title(f"Feature-sensitivity cones ({model_label(model_name)}): permutation-importance\n$R^2$ drop, 6 top SHAP features $\\times$ 2 evaluation protocols")

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color=colors[k], label=lbl) for k, lbl in
               [("in_distribution_R2_drop", "In-distribution"), ("zero_shot_R2_drop", "Zero-shot")]]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.05, 1.0), frameon=False)
    for xi, f in enumerate(short):
        ax.text(xi, -0.9, zmin - 0.01, f, fontsize=7.5, ha="center", rotation=20)

    fig.tight_layout()
    savefig(fig, "fig9_feature_sensitivity_cone.png")


def fig10_error_cdf():
    """Cumulative distribution of absolute zero-shot error, headline models --
    the same diagnostic used in papers 23/24/25/29 of this program."""
    bench = read_json("cross_database_benchmark_results.json")
    models_d = bench["models"]
    y_true = np.array(bench["real_y_true"])
    headline = ["AdaBoost", "RandomForest", "XGBoost", "Bagging"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = {"AdaBoost": "#377eb8", "RandomForest": "#e41a1c", "XGBoost": "#4daf4a", "Bagging": "#ff7f00"}
    for name in headline:
        preds = np.array(models_d[name]["zero_shot_predictions"])
        abs_err = np.abs(preds - y_true)
        xs = np.sort(abs_err)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.plot(xs, ys, lw=2, color=colors[name], label=model_label(name))
    for q in (0.7, 0.9):
        ax.axhline(q, color="gray", lw=0.7, ls=":")
        ax.text(ax.get_xlim()[1] * 0.985, q, f"{int(q*100)}th pct.", fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("Absolute zero-shot error (mmol/g)")
    ax.set_ylabel("Cumulative fraction of 43 real materials")
    ax.set_title("Cumulative distribution of absolute zero-shot error,\nfour headline model families")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    savefig(fig, "fig10_error_cdf.png")


def fig11_partial_dependence():
    """Partial dependence, best zero-shot model's top-2 permutation features --
    the same diagnostic used in papers 24/33/43 of this program."""
    extra = read_json("extra_diagnostics_results.json")
    pd_data = extra["partial_dependence_best_model"]
    model_name = pd_data["model"]
    feats = list(pd_data["features"].keys())
    fig = plt.figure(figsize=(10.5, 4.8))
    axes = panel_grid(fig, 2, hspace=0.35)
    for ax, feat in zip(axes, feats):
        d = pd_data["features"][feat]
        ax.plot(d["grid"], d["avg_log1p_uptake"], "o-", color="#2166ac", lw=2, ms=5)
        ax.set_xlabel(feat.replace("MagpieData ", "").replace("_", " "))
        ax.set_ylabel("Avg. predicted log1p(uptake)")
    fig.suptitle(f"Partial dependence, {model_label(model_name)} (best zero-shot model),\ntop-2 permutation-importance features", y=1.05)
    fig.tight_layout()
    savefig(fig, "fig11_partial_dependence.png")


def fig12_feature_importance_agreement():
    """Cross-model feature-importance agreement -- the same diagnostic used
    in papers 23/33/43 of this program."""
    extra = read_json("extra_diagnostics_results.json")
    overlap = extra["top10_importance_overlap"]
    models = sorted(set(k.split("_vs_")[0] for k in overlap) | set(k.split("_vs_")[1] for k in overlap))
    n = len(models)
    mat = np.full((n, n), np.nan)
    for i, mi in enumerate(models):
        mat[i, i] = 10
    for k, v in overlap.items():
        a, b = k.split("_vs_")
        i, j = models.index(a), models.index(b)
        mat[i, j] = v
        mat[j, i] = v
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=10)
    ax.set_xticks(range(n)); ax.set_xticklabels([model_label(m) for m in models], rotation=40, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels([model_label(m) for m in models])
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if mat[i, j] > 6 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
    cbar.set_label("Top-10 feature-importance overlap (of 10)")
    ax.set_title("Cross-model feature-importance agreement,\ntop-10 Magpie features by native importance")
    fig.tight_layout()
    savefig(fig, "fig12_feature_importance_agreement.png")


if __name__ == "__main__":
    fig1_headline_collapse()
    fig2_bias_variance()
    fig3_learning_curve()
    fig4_shap_summary()
    fig5_feature_space()
    fig6_pareto()
    fig7_noise_hp_sensitivity()
    fig8_ad_error()
    fig9_feature_sensitivity_cone()
    fig10_error_cdf()
    fig11_partial_dependence()
    fig12_feature_importance_agreement()
    print("Done.")
