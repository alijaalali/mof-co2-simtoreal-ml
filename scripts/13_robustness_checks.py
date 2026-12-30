import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'robustness_check_results.json'
SEEDS = [0, 1, 2, 39, 100]
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def all_metrics(y_true, y_pred):
    y_true, y_pred = (np.asarray(y_true, float), np.asarray(y_pred, float))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
    return {'MAE': round(mae, 4), 'RMSE': round(rmse, 4), 'R2': round(r2, 4) if r2 is not None else None}

def build_model(name, seed, scale):
    if name == 'RandomForest':
        return (RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1), False)
    if name == 'AdaBoost':
        return (AdaBoostRegressor(n_estimators=150, random_state=seed), False)
    if name == 'XGBoost':
        return (XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=-1), False)
    if name == 'LinearRegression':
        return (LinearRegression(), True)
    if name == 'Ridge':
        return (Ridge(alpha=1.0, random_state=seed), True)
    raise ValueError(name)

def fit_predict(name, seed, X_train, y_train, X_test):
    model, needs_scaling = build_model(name, seed, None)
    if needs_scaling:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train)
        Xte = scaler.transform(X_test)
    else:
        Xtr, Xte = (X_train, X_test)
    model.fit(Xtr, np.log1p(y_train))
    pred_log = model.predict(Xte)
    pred_log = np.clip(pred_log, -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    return np.expm1(pred_log)

def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g'])
    real = real.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g'])
    X_sim = sim[cols].values.astype(float)
    y_sim = sim['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    X_real = real[cols].values.astype(float)
    y_real = real['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    models = ['RandomForest', 'AdaBoost', 'XGBoost', 'LinearRegression', 'Ridge']
    results = {'seeds_used': SEEDS, 'per_model': {}}
    for name in models:
        t0 = time.time()
        per_seed = {}
        for seed in SEEDS:
            pred = fit_predict(name, seed, X_sim, y_sim, X_real)
            per_seed[str(seed)] = all_metrics(y_real, pred)
        r2s = np.array([v['R2'] for v in per_seed.values() if v['R2'] is not None])
        summary = {'per_seed': per_seed, 'R2_mean': round(float(r2s.mean()), 4), 'R2_std': round(float(r2s.std()), 4), 'R2_range': round(float(r2s.max() - r2s.min()), 4), 'all_negative': bool((r2s < 0).all())}
        results['per_model'][name] = summary
        print(f"{name}: R2 mean={summary['R2_mean']}, std={summary['R2_std']}, all_negative={summary['all_negative']} ({time.time() - t0:.1f}s)", flush=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved: {OUT_PATH}')
if __name__ == '__main__':
    main()
