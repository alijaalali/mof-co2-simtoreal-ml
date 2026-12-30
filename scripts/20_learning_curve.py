import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'learning_curve_results.json'
SEED = 39
RNG = np.random.default_rng(SEED)
MODELS = ['RandomForest', 'XGBoost', 'Bagging']
FRACTIONS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def build_model(name):
    if name == 'RandomForest':
        return RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1)
    if name == 'XGBoost':
        return XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1)
    if name == 'Bagging':
        return BaggingRegressor(n_estimators=50, random_state=SEED, n_jobs=-1)
    raise ValueError(name)

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else None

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
    X_train_full, X_holdout, y_train_full, y_holdout = train_test_split(X_sim_full, y_sim_full, test_size=0.2, random_state=SEED)
    results = {}
    for name in MODELS:
        rows = []
        for frac in FRACTIONS:
            n = max(50, int(round(frac * len(X_train_full))))
            idx = RNG.choice(len(X_train_full), size=n, replace=False)
            Xs, ys = (X_train_full[idx], y_train_full[idx])
            t0 = time.time()
            model = build_model(name)
            model.fit(Xs, np.log1p(ys))
            pred_holdout = np.expm1(np.clip(model.predict(X_holdout), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX))
            pred_real = np.expm1(np.clip(model.predict(X_real), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX))
            holdout_r2 = r2(y_holdout, pred_holdout)
            zero_shot_r2 = r2(y_real, pred_real)
            elapsed = time.time() - t0
            rows.append({'fraction': frac, 'n_train_rows': n, 'holdout_R2': round(holdout_r2, 4), 'zero_shot_R2': round(zero_shot_r2, 4), 'elapsed_sec': round(elapsed, 1)})
            print(f'{name} frac={frac}: n={n} holdout_R2={holdout_r2:.4f} zero_shot_R2={zero_shot_r2:.4f} ({elapsed:.1f}s)', flush=True)
        results[name] = rows
        with open(OUT_PATH, 'w') as f:
            json.dump(results, f, indent=2)
    print(f'\nSaved learning curve results to {OUT_PATH}')
if __name__ == '__main__':
    main()
