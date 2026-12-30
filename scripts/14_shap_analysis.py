import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'shap_analysis_results.json'
SEED = 39
RNG = np.random.default_rng(SEED)
SIM_EXPLAIN_N = 1500
RF_MAX_DEPTH_FOR_SHAP = 15
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def summarize_shap(shap_values, feature_names, top_n=25):
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    return [{'feature': feature_names[i], 'mean_abs_shap': round(float(mean_abs[i]), 6)} for i in order[:top_n]]

def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g'])
    real = real.dropna(subset=cols + ['co2_uptake_0p15bar_mmol_g'])
    X_sim = sim[cols].values.astype(float)
    y_sim = sim['co2_uptake_0p15bar_mmol_g'].values.astype(float)
    X_real = real[cols].values.astype(float)
    print(f'Fitting depth-bounded RandomForestRegressor (max_depth={RF_MAX_DEPTH_FOR_SHAP}) on {len(X_sim)} sim rows...', flush=True)
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=300, max_depth=RF_MAX_DEPTH_FOR_SHAP, random_state=SEED, n_jobs=-1)
    rf.fit(X_sim, np.log1p(y_sim))
    print(f'Fit done in {time.time() - t0:.1f}s. Building TreeExplainer...', flush=True)
    explainer = shap.TreeExplainer(rf)
    idx = RNG.choice(len(X_sim), size=min(SIM_EXPLAIN_N, len(X_sim)), replace=False)
    X_sim_sample = X_sim[idx]
    print(f'Computing SHAP on {len(X_sim_sample)} simulated (in-distribution) rows...', flush=True)
    t0 = time.time()
    sv_sim = explainer.shap_values(X_sim_sample, check_additivity=False)
    print(f'  done in {time.time() - t0:.1f}s', flush=True)
    print(f'Computing SHAP on {len(X_real)} real (zero-shot) rows...', flush=True)
    t0 = time.time()
    sv_real = explainer.shap_values(X_real, check_additivity=False)
    print(f'  done in {time.time() - t0:.1f}s', flush=True)
    in_dist_top = summarize_shap(sv_sim, cols)
    zero_shot_top = summarize_shap(sv_real, cols)
    print('\nIn-distribution (simulated sample) top 10 features:')
    for r in in_dist_top[:10]:
        print(f"  {r['feature']:30s} {r['mean_abs_shap']}")
    print('\nZero-shot (real, 43 materials) top 10 features:')
    for r in zero_shot_top[:10]:
        print(f"  {r['feature']:30s} {r['mean_abs_shap']}")
    in_names = {r['feature'] for r in in_dist_top[:10]}
    zs_names = {r['feature'] for r in zero_shot_top[:10]}
    overlap = len(in_names & zs_names)
    print(f'\nTop-10 feature overlap (in-distribution vs zero-shot): {overlap}/10')
    results = {'in_distribution_top_features': in_dist_top, 'zero_shot_top_features': zero_shot_top, 'n_sim_explained': int(len(idx)), 'n_real_explained': int(len(X_real)), 'top10_overlap_count': overlap, 'rf_max_depth': RF_MAX_DEPTH_FOR_SHAP}
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved SHAP analysis results to {OUT_PATH}')
if __name__ == '__main__':
    main()
