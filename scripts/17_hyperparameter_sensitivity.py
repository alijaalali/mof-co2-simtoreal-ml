import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor, AdaBoostRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'hyperparam_sensitivity_results.json'
SEED = 39
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
N_CV_FOLDS = 5
EXCLUDED_NO_HYPERPARAM = ['LinearRegression']
GRIDS = {'RandomForest': ('n_estimators', [50, 150, 300], lambda v: (RandomForestRegressor(n_estimators=v, random_state=SEED, n_jobs=-1), False)), 'ExtraTrees': ('n_estimators', [50, 150, 300], lambda v: (ExtraTreesRegressor(n_estimators=v, random_state=SEED, n_jobs=-1), False)), 'Bagging': ('n_estimators', [20, 50, 100], lambda v: (BaggingRegressor(n_estimators=v, random_state=SEED, n_jobs=-1), False)), 'AdaBoost': ('n_estimators', [50, 100, 200], lambda v: (AdaBoostRegressor(n_estimators=v, random_state=SEED), False)), 'XGBoost': ('n_estimators', [50, 150, 300], lambda v: (XGBRegressor(n_estimators=v, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1), False))}
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else None

def fit_predict(builder, val, needs_scaling, X_train, y_train_log, X_eval):
    model, _ = builder(val)
    if needs_scaling:
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_eval = scaler.transform(X_eval)
    model.fit(X_train, y_train_log)
    pred_log = np.clip(model.predict(X_eval), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    return np.expm1(pred_log)

def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g']).reset_index(drop=True)
    real = real.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g']).reset_index(drop=True)
    X_sim = sim[cols].values.astype(float)
    y_sim = sim['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    X_real = real[cols].values.astype(float)
    y_real = real['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    y_sim_log = np.log1p(y_sim)
    kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    print(f'Excluded (no real capacity hyperparameter): {EXCLUDED_NO_HYPERPARAM}', flush=True)
    results = {}
    for name, (param_name, values, builder) in GRIDS.items():
        results[name] = {'param_name': param_name, 'grid': []}
        for val in values:
            t0 = time.time()
            try:
                _, needs_scaling = builder(val)
                oof_pred = np.zeros_like(y_sim)
                for train_idx, test_idx in kf.split(X_sim):
                    pred = fit_predict(builder, val, needs_scaling, X_sim[train_idx], y_sim_log[train_idx], X_sim[test_idx])
                    oof_pred[test_idx] = pred
                in_dist_r2 = r2(y_sim, oof_pred)
                pred_real = fit_predict(builder, val, needs_scaling, X_sim, y_sim_log, X_real)
                zero_shot_r2 = r2(y_real, pred_real)
                elapsed = time.time() - t0
                print(f'  {name:16s} {param_name}={val}  in-dist R2={in_dist_r2:.4f}  zero-shot R2={zero_shot_r2:.4f}  ({elapsed:.1f}s)', flush=True)
                results[name]['grid'].append({'value': val, 'in_dist_R2': round(in_dist_r2, 4), 'zero_shot_R2': round(zero_shot_r2, 4), 'elapsed_sec': round(elapsed, 1)})
            except Exception as e:
                print(f'  {name:16s} {param_name}={val}  FAILED: {e}', flush=True)
                results[name]['grid'].append({'value': val, 'error': str(e)})
        with open(OUT_PATH, 'w') as f:
            json.dump(results, f, indent=2)
    print(f'\nSaved hyperparameter-sensitivity results to {OUT_PATH}')
if __name__ == '__main__':
    main()
