import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
BENCH_PATH = BASE / "data" / "cross_database_benchmark_results.json"
REAL_PATH = BASE / "data" / "real_co2_dataset.csv"
HOLDOUT_PATH = BASE / "data" / "si_indistribution_holdout_predictions.json"
OUT_PATH = BASE / "data" / "posthoc_extended_results.json"

RNG = np.random.default_rng(39)
N_BOOT = 5000

COMMON_METALS = {
    "Zn", "Cu", "Zr", "Al", "Fe", "Co", "Ni", "Cr", "Mn", "Cd", "Mg",
    "Ca", "La", "Ce", "Y", "In", "Ga", "Sc", "Ti", "V", "Nb", "Mo",
    "W", "Pb", "Bi", "Ag", "Au", "Pt", "Pd", "Sn", "Sr", "Ba", "Na",
    "K", "Li", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "U", "Th", "Hf", "Ta", "Re", "Ru", "Rh", "Ir", "Os",
}


def metal_of_formula(formula):
    tokens = re.findall(r"[A-Z][a-z]?", str(formula))
    for t in tokens:
        if t in COMMON_METALS:
            return t
    return tokens[0] if tokens else "Unknown"


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - ss_res / ss_tot)


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def signed_bias(y_true, y_pred):
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def loo_affine_recalibration(y_true, y_pred):
    """Leave-one-out affine recalibration: fit y = a*pred + b on the other
    n-1 points, apply to the held-out point. Avoids circularity (no point
    is ever corrected using information from itself)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    corrected = np.empty(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X = np.vstack([y_pred[mask], np.ones(mask.sum())]).T
        coef, *_ = np.linalg.lstsq(X, y_true[mask], rcond=None)
        a, b = coef
        corrected[i] = a * y_pred[i] + b
    return corrected


def cluster_bootstrap_r2_ci(y_true, y_pred, clusters, n_boot=N_BOOT):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
    boot_r2 = []
    for _ in range(n_boot):
        chosen = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in chosen])
        boot_r2.append(r2(y_true[idx], y_pred[idx]))
    boot_r2 = np.array(boot_r2)
    return {
        "point_estimate": r2(y_true, y_pred),
        "ci_lo": float(np.nanpercentile(boot_r2, 2.5)),
        "ci_hi": float(np.nanpercentile(boot_r2, 97.5)),
        "n_boot": n_boot,
        "n_clusters": len(uniq),
    }


def loso_jackknife_r2(y_true, y_pred, clusters):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    vals = []
    for c in uniq:
        mask = clusters != c
        vals.append(r2(y_true[mask], y_pred[mask]))
    vals = np.array(vals)
    return {
        "n_clusters": len(uniq),
        "r2_min": float(vals.min()),
        "r2_max": float(vals.max()),
        "r2_range": float(vals.max() - vals.min()),
        "all_negative": bool(np.all(vals < 0)),
    }


def conformal_coverage(holdout_true, holdout_pred, real_true, real_pred, levels=(0.5, 0.8, 0.9, 0.95, 0.99)):
    holdout_resid = np.abs(np.asarray(holdout_true) - np.asarray(holdout_pred))
    real_resid = np.abs(np.asarray(real_true) - np.asarray(real_pred))
    out = {}
    for lev in levels:
        q = float(np.quantile(holdout_resid, lev))
        empirical = float(np.mean(real_resid <= q))
        out[f"{int(lev*100)}%"] = {"nominal": lev, "interval_halfwidth": q, "empirical_coverage": empirical}
    return out


def main():
    bench = json.load(open(BENCH_PATH))
    real_df = pd.read_csv(REAL_PATH)
    holdout = json.load(open(HOLDOUT_PATH))

    names = bench["real_material_names"]
    y_true = np.array(bench["real_y_true"], dtype=float)
    models = bench["models"]

    assert list(real_df["material_name"]) == names, "material order mismatch"
    real_df = real_df.set_index("material_name").loc[names].reset_index()

    metals = real_df["composition_reduced_formula"].apply(metal_of_formula).values
    top5 = pd.Series(metals).value_counts().head(5).index.tolist()
    metal_group = np.array([m if m in top5 else "Other" for m in metals])

    primary_doi = real_df["source_doi"].apply(lambda s: str(s).split(",")[0].strip()).values

    results = {"n_real": len(names), "metal_groups_used": top5 + ["Other"]}

    recal = {}
    for mname, mres in models.items():
        pred = np.array(mres["zero_shot_predictions"], dtype=float)
        raw_r2 = mres["zero_shot"]["R2"]
        raw_mae = mres["zero_shot"]["MAE"]
        raw_bias = signed_bias(y_true, pred)
        corrected = loo_affine_recalibration(y_true, pred)
        recal[mname] = {
            "raw_R2": raw_r2,
            "raw_MAE": raw_mae,
            "raw_bias": raw_bias,
            "loo_affine_corrected_R2": r2(y_true, corrected),
            "loo_affine_corrected_MAE": mae(y_true, corrected),
            "loo_affine_corrected_bias": signed_bias(y_true, corrected),
        }
    results["affine_recalibration_loo"] = recal

    headline_models = ["AdaBoost", "RandomForest", "XGBoost", "CatBoost", "LinearRegression", "Ridge"]
    cluster_ci = {}
    for mname in headline_models:
        pred = np.array(models[mname]["zero_shot_predictions"], dtype=float)
        cluster_ci[mname] = cluster_bootstrap_r2_ci(y_true, pred, primary_doi)
    results["cluster_bootstrap_ci_zero_shot_R2"] = cluster_ci

    worst_n = 15
    worst_tables = {}
    for mname in ["AdaBoost", "RandomForest", "XGBoost", "LinearRegression"]:
        pred = np.array(models[mname]["zero_shot_predictions"], dtype=float)
        resid = pred - y_true
        order = np.argsort(-np.abs(resid))[:worst_n]
        rows = []
        for i in order:
            rows.append({
                "material": names[i],
                "metal": metal_group[i],
                "y_true": float(y_true[i]),
                "y_pred": float(pred[i]),
                "signed_error": float(resid[i]),
            })
        worst_tables[mname] = rows
    results["worst_residuals"] = worst_tables

    subgroup_bias = {}
    for mname in ["AdaBoost", "RandomForest", "XGBoost", "LinearRegression"]:
        pred = np.array(models[mname]["zero_shot_predictions"], dtype=float)
        by_group = {}
        for g in top5 + ["Other"]:
            mask = metal_group == g
            n = int(mask.sum())
            if n == 0:
                continue
            by_group[g] = {
                "n": n,
                "mean_signed_bias": signed_bias(y_true[mask], pred[mask]),
                "mean_abs_error": mae(y_true[mask], pred[mask]),
            }
        subgroup_bias[mname] = by_group
    results["signed_bias_by_metal_group"] = subgroup_bias

    model_names = list(models.keys())
    pred_matrix = np.array([models[m]["zero_shot_predictions"] for m in model_names])
    rank_corr = np.zeros((len(model_names), len(model_names)))
    for i in range(len(model_names)):
        for j in range(len(model_names)):
            rank_corr[i, j] = stats.spearmanr(pred_matrix[i], pred_matrix[j]).correlation
    off_diag = rank_corr[~np.eye(len(model_names), dtype=bool)]
    results["cross_model_rank_correlation"] = {
        "model_order": model_names,
        "matrix": rank_corr.tolist(),
        "mean_pairwise_spearman": float(np.nanmean(off_diag)),
        "min_pairwise_spearman": float(np.nanmin(off_diag)),
        "max_pairwise_spearman": float(np.nanmax(off_diag)),
    }

    loso = {}
    for mname in headline_models:
        pred = np.array(models[mname]["zero_shot_predictions"], dtype=float)
        loso[mname] = loso_jackknife_r2(y_true, pred, primary_doi)
    results["loso_jackknife"] = loso

    conformal = {}
    for mname in model_names:
        if mname not in holdout:
            continue
        h_true = holdout[mname]["y_true"]
        h_pred = holdout[mname]["y_pred"]
        pred = models[mname]["zero_shot_predictions"]
        conformal[mname] = conformal_coverage(h_true, h_pred, y_true, pred)
    results["conformal_coverage"] = conformal

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved extended post-hoc analysis to {OUT_PATH}")

    print("\n--- Affine recalibration (LOO) headline numbers ---")
    for m in headline_models:
        r = recal[m]
        print(f"  {m:18s} raw R2={r['raw_R2']:+.3f} bias={r['raw_bias']:+.3f}  ->  corrected R2={r['loo_affine_corrected_R2']:+.3f} bias={r['loo_affine_corrected_bias']:+.3f}")

    print("\n--- Cluster-bootstrap CI (zero-shot R2, 33 source-paper clusters) ---")
    for m, v in cluster_ci.items():
        print(f"  {m:18s} R2={v['point_estimate']:+.3f}  95% CI [{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}]")

    print("\n--- LOSO jackknife ---")
    for m, v in loso.items():
        print(f"  {m:18s} R2 range over 33 source-paper removals: [{v['r2_min']:+.3f}, {v['r2_max']:+.3f}] all_negative={v['all_negative']}")

    print(f"\nMean pairwise Spearman rank correlation across 24 models: {results['cross_model_rank_correlation']['mean_pairwise_spearman']:.3f}")


if __name__ == "__main__":
    main()
