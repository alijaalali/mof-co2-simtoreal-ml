import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'bias_variance_results.json'
SEED = 39
RNG = np.random.default_rng(SEED)
B_BOOTSTRAP = 15
N_TRAIN_PER_REPLICATE = 20000
N_HELDOUT_ROWS = 5000
N_EVAL_SUBSAMPLE = 2000
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def build_model(name):
    if name == 'RandomForest':
        return (RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1), False)
    if name == 'ExtraTrees':
        return (ExtraTreesRegressor(n_estimators=150, random_state=SEED, n_jobs=-1), False)
    if name == 'Bagging':
        return (BaggingRegressor(n_estimators=50, random_state=SEED, n_jobs=-1), False)
    if name == 'AdaBoost':
        return (AdaBoostRegressor(n_estimators=100, random_state=SEED), False)
    if name == 'XGBoost':
        return (XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1), False)
    if name == 'LinearRegression':
        return (LinearRegression(), True)
    raise ValueError(name)

def fit_predict(name, X_train, y_train_log, X_eval1, X_eval2):
    model, needs_scaling = build_model(name)
    if needs_scaling:
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_eval1 = scaler.transform(X_eval1)
        X_eval2 = scaler.transform(X_eval2)
    model.fit(X_train, y_train_log)
    p1 = np.clip(model.predict(X_eval1), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    p2 = np.clip(model.predict(X_eval2), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    return (np.expm1(p1), np.expm1(p2))

def bias_variance(preds, y_true):
    main_pred = preds.mean(axis=0)
    bias_sq = float(np.mean((main_pred - y_true) ** 2))
    variance = float(np.mean(preds.var(axis=0)))
    observed_mse = float(np.mean((preds - y_true[None, :]) ** 2))
    return {'bias_sq': round(bias_sq, 4), 'variance': round(variance, 4), 'observed_mse': round(observed_mse, 4), 'bias_plus_var': round(bias_sq + variance, 4)}

def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g']).reset_index(drop=True)
    real = real.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g']).reset_index(drop=True)
    X_sim_full = sim[cols].values.astype(float)
    y_sim_full = sim['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    X_real = real[cols].values.astype(float)
    y_real = real['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    n = len(X_sim_full)
    all_idx = np.arange(n)
    RNG.shuffle(all_idx)
    heldout_idx = all_idx[:N_HELDOUT_ROWS]
    pool_idx = all_idx[N_HELDOUT_ROWS:]
    X_pool, y_pool = (X_sim_full[pool_idx], y_sim_full[pool_idx])
    X_heldout, y_heldout = (X_sim_full[heldout_idx], y_sim_full[heldout_idx])
    eval_idx = RNG.choice(len(y_heldout), size=min(N_EVAL_SUBSAMPLE, len(y_heldout)), replace=False)
    X_indist_eval, y_indist_eval = (X_heldout[eval_idx], y_heldout[eval_idx])
    X_zs_eval, y_zs_eval = (X_real, y_real)
    models = ['RandomForest', 'ExtraTrees', 'Bagging', 'AdaBoost', 'XGBoost', 'LinearRegression']
    results = {}
    for name in models:
        print(f'\n--- {name} ---', flush=True)
        t0 = time.time()
        preds_indist = np.zeros((B_BOOTSTRAP, len(y_indist_eval)))
        preds_zs = np.zeros((B_BOOTSTRAP, len(y_zs_eval)))
        try:
            for b in range(B_BOOTSTRAP):
                boot_idx = RNG.choice(len(X_pool), size=N_TRAIN_PER_REPLICATE, replace=True)
                p1, p2 = fit_predict(name, X_pool[boot_idx], np.log1p(y_pool[boot_idx]), X_indist_eval, X_zs_eval)
                preds_indist[b] = p1
                preds_zs[b] = p2
            elapsed = time.time() - t0
            bv_indist = bias_variance(preds_indist, y_indist_eval)
            bv_zs = bias_variance(preds_zs, y_zs_eval)
            print(f'  in-dist: {bv_indist}')
            print(f'  zero-shot: {bv_zs}')
            print(f'  elapsed={elapsed:.1f}s', flush=True)
            results[name] = {'in_distribution': bv_indist, 'zero_shot': bv_zs, 'elapsed_sec': round(elapsed, 1)}
        except Exception as e:
            print(f'  FAILED: {e}', flush=True)
            results[name] = {'error': str(e)}
        with open(OUT_PATH, 'w') as f:
            json.dump(results, f, indent=2)
    print(f'\nSaved bias-variance decomposition results to {OUT_PATH}')
if __name__ == '__main__':
    main()
