import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor, AdaBoostRegressor
from sklearn.inspection import partial_dependence
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'extra_diagnostics_results.json'
SEED = 39
IMPORTANCE_MODELS = ['RandomForest', 'ExtraTrees', 'XGBoost', 'Bagging']
BEST_MODEL = 'AdaBoost'
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)

def get_feature_importances(model):
    if hasattr(model, 'feature_importances_'):
        return model.feature_importances_
    if isinstance(model, BaggingRegressor):
        return np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    return None
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def build_model(name):
    return {'RandomForest': RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), 'ExtraTrees': ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), 'XGBoost': XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1), 'Bagging': BaggingRegressor(n_estimators=75, random_state=SEED, n_jobs=-1), 'AdaBoost': AdaBoostRegressor(n_estimators=150, random_state=SEED)}[name]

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
    X_sim = sim[cols].values.astype(float)
    y_sim = sim['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    X_real = real[cols].values.astype(float)
    y_real = real['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    results = {}
    mean_pred = np.full_like(y_sim, y_sim.mean())
    naive_indist_r2 = r2(y_sim, mean_pred)
    naive_indist_mae = float(np.mean(np.abs(y_sim - mean_pred)))
    naive_zs_pred = np.full_like(y_real, y_sim.mean())
    naive_zs_r2 = r2(y_real, naive_zs_pred)
    naive_zs_mae = float(np.mean(np.abs(y_real - naive_zs_pred)))
    results['naive_baseline'] = {'in_distribution_R2': round(naive_indist_r2, 4), 'in_distribution_MAE': round(naive_indist_mae, 4), 'zero_shot_R2': round(naive_zs_r2, 4), 'zero_shot_MAE': round(naive_zs_mae, 4)}
    print(f'Naive train-mean baseline: in-dist R2={naive_indist_r2:.4f} MAE={naive_indist_mae:.4f}; zero-shot R2={naive_zs_r2:.4f} MAE={naive_zs_mae:.4f}', flush=True)
    corr_cols = cols[:15]
    corr = sim[corr_cols].corr(numeric_only=True).to_numpy()
    results['feature_correlation'] = {'columns': corr_cols, 'matrix': [[round(float(v), 3) for v in row] for row in corr]}
    fitted = {}
    for name in set(IMPORTANCE_MODELS + [BEST_MODEL]):
        t0 = time.time()
        model = build_model(name)
        model.fit(X_sim, np.log1p(y_sim))
        fitted[name] = model
        print(f'Fit {name} in {time.time() - t0:.1f}s', flush=True)
    importance_by_model = {}
    for name in IMPORTANCE_MODELS:
        model = fitted[name]
        imp = get_feature_importances(model)
        top_idx = np.argsort(imp)[::-1][:15]
        importance_by_model[name] = [{'feature': cols[i], 'importance': round(float(imp[i]), 5)} for i in top_idx]
    results['feature_importance_by_model'] = importance_by_model
    top10_sets = {name: {r['feature'] for r in rows[:10]} for name, rows in importance_by_model.items()}
    pairwise_overlap = {}
    names = list(top10_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = (names[i], names[j])
            pairwise_overlap[f'{a}_vs_{b}'] = len(top10_sets[a] & top10_sets[b])
    results['top10_importance_overlap'] = pairwise_overlap
    print(f'Top-10 feature-importance overlap across models: {pairwise_overlap}', flush=True)
    best_imp = get_feature_importances(fitted[BEST_MODEL])
    if best_imp is not None:
        top2 = np.argsort(best_imp)[::-1][:2]
        pdp_out = {}
        for i in top2:
            pdp = partial_dependence(fitted[BEST_MODEL], X_sim, features=[int(i)], kind='average', grid_resolution=15)
            pdp_out[cols[i]] = {'grid': [round(float(v), 4) for v in np.ravel(pdp['grid_values'][0])], 'avg_log1p_uptake': [round(float(v), 4) for v in np.ravel(pdp['average'][0])]}
        results['partial_dependence_best_model'] = {'model': BEST_MODEL, 'features': pdp_out}
        print(f"Partial dependence computed for {BEST_MODEL}'s top-2 features: {[cols[i] for i in top2]}", flush=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved extra diagnostics to {OUT_PATH}')
if __name__ == '__main__':
    main()
