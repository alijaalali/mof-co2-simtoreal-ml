import json
from pathlib import Path
import numpy as np
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
DIAG_PATH = DATA_DIR / 'feature_space_diagnostics.json'
BENCH_PATH = DATA_DIR / 'cross_database_benchmark_results.json'
OUT_PATH = DATA_DIR / 'ad_error_correlation_results.json'
MODELS = ['RandomForest', 'AdaBoost', 'LinearRegression']

def main():
    with open(DIAG_PATH) as f:
        diag = json.load(f)
    ad = diag['applicability_domain']
    mean_knn_dist = np.array(ad['mean_knn5_distance'])
    real_names_ad = ad['real_material_names']
    with open(BENCH_PATH) as f:
        bench = json.load(f)
    real_names_bench = bench['real_material_names']
    y_true = np.array(bench['real_y_true'])
    assert real_names_ad == real_names_bench, 'material order mismatch between diagnostics and benchmark files'
    results = {}
    for name in MODELS:
        y_pred = np.array(bench['models'][name]['zero_shot_predictions'])
        abs_err = np.abs(y_true - y_pred)
        corr = float(np.corrcoef(mean_knn_dist, abs_err)[0, 1])
        order = np.argsort(mean_knn_dist)
        n = len(order)
        low_idx = order[:n // 3]
        high_idx = order[-(n // 3):]
        results[name] = {'pearson_r_dist_vs_abs_error': round(corr, 4), 'n_materials': int(n), 'mean_abs_error_closest_tertile': round(float(abs_err[low_idx].mean()), 4), 'mean_abs_error_farthest_tertile': round(float(abs_err[high_idx].mean()), 4), 'per_material_distance': mean_knn_dist.tolist(), 'per_material_abs_error': abs_err.tolist(), 'material_names': real_names_bench}
        print(f"{name}: Pearson r(AD-distance, |zero-shot error|) = {corr:.4f} (n={n}); closest-tertile mean |err|={results[name]['mean_abs_error_closest_tertile']}, farthest-tertile mean |err|={results[name]['mean_abs_error_farthest_tertile']}")
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved AD-error correlation results to {OUT_PATH}')
if __name__ == '__main__':
    main()
