import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SEED = 39
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
META_COLS = {'material_name', 'hashkey', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'composition_source', 'source_doi', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g'}
TOP_FEATURES = ['MagpieData avg_dev NUnfilled', 'MagpieData maximum Electronegativity', 'MagpieData avg_dev MendeleevNumber', 'MagpieData avg_dev CovalentRadius', 'MagpieData mean MendeleevNumber', 'MagpieData avg_dev NdValence']

def main():
    sim = pd.read_csv(DATA_DIR / 'simulated_hmof_co2_dataset_features.csv')
    real = pd.read_csv(DATA_DIR / 'real_co2_dataset_features.csv')
    cols = [c for c in sim.columns if c not in META_COLS and c in real.columns]
    cols = [c for c in cols if sim[c].dtype != object]
    y_sim = sim['co2_uptake_0p15bar_mmol_g'].to_numpy()
    y_real = real['co2_uptake_0p15bar_mmol_g'].to_numpy()
    X_sim = sim[cols].to_numpy()
    X_real = real[cols].to_numpy()
    feat_idx = {c: i for i, c in enumerate(cols)}
    X_tr, X_ho, y_tr, y_ho = train_test_split(X_sim, y_sim, test_size=0.2, random_state=SEED)
    results = {}
    for model_name, model in [('AdaBoost', AdaBoostRegressor(n_estimators=100, random_state=SEED)), ('RandomForest', RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1))]:
        t0 = time.time()
        model.fit(X_tr, np.log1p(y_tr))
        print(f'Fit {model_name} in {time.time() - t0:.1f}s', flush=True)

        def scorer(est, X, y):
            pred_log1p = np.clip(est.predict(X), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
            pred = np.expm1(pred_log1p)
            ss_res = np.sum((y - pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            return 1 - ss_res / ss_tot
        t0 = time.time()
        rng = np.random.RandomState(SEED)
        id_drop = {}
        base_id = scorer(model, X_ho, y_ho)
        for f in TOP_FEATURES:
            j = feat_idx[f]
            drops = []
            for rep in range(10):
                Xp = X_ho.copy()
                rng.shuffle(Xp[:, j])
                drops.append(base_id - scorer(model, Xp, y_ho))
            id_drop[f] = float(np.mean(drops))
        print(f'  in-dist permutation importance done in {time.time() - t0:.1f}s', flush=True)
        t0 = time.time()
        base_zs = scorer(model, X_real, y_real)
        zs_drop = {}
        for f in TOP_FEATURES:
            j = feat_idx[f]
            drops = []
            for rep in range(10):
                Xp = X_real.copy()
                rng.shuffle(Xp[:, j])
                drops.append(base_zs - scorer(model, Xp, y_real))
            zs_drop[f] = float(np.mean(drops))
        print(f'  zero-shot permutation importance done in {time.time() - t0:.1f}s', flush=True)
        results[model_name] = {'base_R2_in_distribution': float(base_id), 'base_R2_zero_shot': float(base_zs), 'in_distribution_R2_drop': id_drop, 'zero_shot_R2_drop': zs_drop}
        print(f'{model_name}: base ID R2={base_id:.4f} ZS R2={base_zs:.4f}', flush=True)
        print(f'  ID drops: {id_drop}')
        print(f'  ZS drops: {zs_drop}')
    out_path = DATA_DIR / 'feature_sensitivity_cone_results.json'
    json.dump(results, open(out_path, 'w'), indent=2)
    print(f'\nSaved feature-sensitivity results to {out_path}')
if __name__ == '__main__':
    main()
