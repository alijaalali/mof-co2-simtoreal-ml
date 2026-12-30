import json
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
BENCH_PATH = DATA_DIR / 'cross_database_benchmark_results.json'
OUT_PATH = DATA_DIR / 'williams_leverage_results.json'
MODELS = ['RandomForest', 'AdaBoost', 'LinearRegression']
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def main():
    sim = pd.read_csv(SIM_PATH)
    with open(BENCH_PATH) as f:
        bench = json.load(f)
    real_names = bench['real_material_names']
    y_true = np.array(bench['real_y_true'])
    cols = [c for c in sim.columns if c not in META_COLS]
    sim = sim.dropna(subset=cols)
    X_sim = sim[cols].values.astype(float)
    real = pd.read_csv(DATA_DIR / 'real_co2_dataset_features.csv')
    real = real.dropna(subset=[c for c in cols if c in real.columns])
    cols = [c for c in cols if c in real.columns]
    X_sim = sim[cols].values.astype(float)
    X_real = real[cols].values.astype(float)
    mu = X_sim.mean(axis=0)
    sigma = X_sim.std(axis=0)
    sigma[sigma == 0] = 1.0
    Xs_sim = (X_sim - mu) / sigma
    Xs_real = (X_real - mu) / sigma
    n, p = Xs_sim.shape
    XtX_inv = np.linalg.pinv(Xs_sim.T @ Xs_sim)
    leverage = np.einsum('ij,jk,ik->i', Xs_real, XtX_inv, Xs_real)
    h_star = 3.0 * (p + 1) / n
    results = {'n_train': int(n), 'n_features': int(p), 'h_star': float(h_star), 'material_names': real_names, 'leverage': leverage.tolist(), 'models': {}}
    for name in MODELS:
        y_pred = np.array(bench['models'][name]['zero_shot_predictions'])
        in_dist_rmse = bench['models'][name]['in_distribution']['RMSE']
        resid = y_true - y_pred
        std_resid = resid / in_dist_rmse
        n_outside_leverage = int((leverage > h_star).sum())
        n_outside_residual = int((np.abs(std_resid) > 3).sum())
        results['models'][name] = {'standardized_residual': std_resid.tolist(), 'in_distribution_rmse_used_as_scale': in_dist_rmse, 'n_outside_leverage_threshold': n_outside_leverage, 'n_outside_residual_band': n_outside_residual}
        print(f'{name}: {n_outside_leverage}/{len(leverage)} real materials exceed leverage threshold h*={h_star:.4f}; {n_outside_residual}/{len(leverage)} exceed |std.resid|>3')
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved Williams-leverage results to {OUT_PATH}')
if __name__ == '__main__':
    main()
