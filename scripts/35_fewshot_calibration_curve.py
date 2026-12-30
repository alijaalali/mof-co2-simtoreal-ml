import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
BENCH_PATH = BASE / "data" / "cross_database_benchmark_results.json"
OUT_PATH = BASE / "data" / "fewshot_calibration_results.json"

RNG = np.random.default_rng(39)
N_REPEATS = 300
N_LEVELS = [1, 2, 3, 5, 10, 15, 20, 30]
HEADLINE_MODELS = ["AdaBoost", "RandomForest", "XGBoost", "CatBoost", "LinearRegression", "Ridge"]


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def affine_fit_apply(calib_true, calib_pred, test_pred):
    X = np.vstack([calib_pred, np.ones(len(calib_pred))]).T
    coef, *_ = np.linalg.lstsq(X, calib_true, rcond=None)
    a, b = coef
    return a * test_pred + b


def main():
    bench = json.load(open(BENCH_PATH))
    y_true = np.array(bench["real_y_true"], dtype=float)
    n_total = len(y_true)
    models = bench["models"]

    results = {}
    for mname in HEADLINE_MODELS:
        pred = np.array(models[mname]["zero_shot_predictions"], dtype=float)
        raw_r2 = r2(y_true, pred)
        curve = {"raw_zero_shot_R2": raw_r2, "by_n_calibration": {}}
        for n_calib in N_LEVELS:
            if n_calib >= n_total - 3:
                continue
            reps = []
            for _ in range(N_REPEATS):
                idx = RNG.permutation(n_total)
                calib_idx, test_idx = idx[:n_calib], idx[n_calib:]
                corrected_test = affine_fit_apply(y_true[calib_idx], pred[calib_idx], pred[test_idx])
                reps.append(r2(y_true[test_idx], corrected_test))
            reps = np.array(reps)
            curve["by_n_calibration"][n_calib] = {
                "mean_R2": float(np.mean(reps)),
                "median_R2": float(np.median(reps)),
                "p25": float(np.percentile(reps, 25)),
                "p75": float(np.percentile(reps, 75)),
            }
        results[mname] = curve

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved few-shot calibration curve results to {OUT_PATH}")
    for m, c in results.items():
        print(f"\n{m} (raw zero-shot R2={c['raw_zero_shot_R2']:+.3f})")
        for n, v in c["by_n_calibration"].items():
            print(f"  N_calib={n:3d}  median corrected R2={v['median_R2']:+.3f}  [{v['p25']:+.3f}, {v['p75']:+.3f}]")


if __name__ == "__main__":
    main()
