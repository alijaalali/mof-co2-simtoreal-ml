import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
mz = importlib.import_module('10_model_zoo')
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'cross_database_benchmark_results.json'
SEED = 39
RNG = np.random.default_rng(SEED)
N_CV_FOLDS = 5
TARGET_COL_SIM = 'co2_uptake_0p15bar_mmol_g'
TARGET_COL_REAL = 'co2_uptake_0p15bar_mmol_g'
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)

def magpie_feature_cols(df):
    meta_cols = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}
    return [c for c in df.columns if c not in meta_cols]

def mad(y_true, y_pred):
    return float(np.median(np.abs(y_true - y_pred)))

def masked_mape(y_true, y_pred, eps=1e-06):
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return None
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def smape(y_true, y_pred, eps=1e-09):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0 + eps
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)

def msle(y_true, y_pred):
    yt = np.clip(y_true, 0, None)
    yp = np.clip(y_pred, 0, None)
    return float(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2))

def mase(y_true, y_pred, naive_mae):
    if naive_mae is None or naive_mae == 0:
        return None
    return float(np.mean(np.abs(y_true - y_pred)) / naive_mae)

def all_metrics(y_true, y_pred, naive_mae=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': masked_mape(y_true, y_pred), 'SMAPE': smape(y_true, y_pred), 'MSLE': msle(y_true, y_pred), 'MASE': mase(y_true, y_pred, naive_mae), 'MAD': mad(y_true, y_pred)}

def fit_predict(name, spec, X_train, y_train, X_test):
    estimator, needs_scaling = spec['needs_scaling_tuple']
    slow = spec['slow']
    sub_n = mz.SLOW_MODEL_SUBSAMPLE.get(name)
    Xtr, ytr = (X_train, y_train)
    if slow and sub_n and (len(Xtr) > sub_n):
        idx = RNG.choice(len(Xtr), size=sub_n, replace=False)
        Xtr, ytr = (Xtr[idx], ytr[idx])
    if needs_scaling:
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(X_test)
    else:
        Xtr_s, Xte_s = (Xtr, X_test)
    ytr_log = np.log1p(ytr)
    model = mz.build(name)
    model.fit(Xtr_s, ytr_log)
    pred_log = model.predict(Xte_s)
    pred_log = np.clip(pred_log, -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    pred = np.expm1(pred_log)
    return pred

def main():
    print('Loading datasets...', flush=True)
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    print(f'Simulated (training) rows: {len(sim)}; Real (zero-shot test) rows: {len(real)}', flush=True)
    feat_cols = [c for c in magpie_feature_cols(sim) if c in magpie_feature_cols(real)]
    print(f'Common Magpie feature columns: {len(feat_cols)}', flush=True)
    sim = sim.dropna(subset=feat_cols + [TARGET_COL_SIM])
    real = real.dropna(subset=feat_cols + [TARGET_COL_REAL])
    X_sim = sim[feat_cols].values.astype(float)
    y_sim = sim[TARGET_COL_SIM].values.astype(float)
    X_real = real[feat_cols].values.astype(float)
    y_real = real[TARGET_COL_REAL].values.astype(float)
    naive_mae_real = float(np.mean(np.abs(y_real - np.mean(y_sim))))
    specs = {}
    for name, s in mz.all_model_specs().items():
        specs[name] = dict(s)
    classical_tuples = mz.make_models()
    for name in classical_tuples:
        specs[name]['needs_scaling_tuple'] = (None, specs[name]['needs_scaling'])
    for name in mz.make_neural_models():
        specs[name]['needs_scaling_tuple'] = (None, False)
    results = {'n_sim': len(sim), 'n_real': len(real), 'n_features': len(feat_cols), 'models': {}}
    kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    for name in mz.all_model_specs():
        t0 = time.time()
        print(f'=== {name} ===', flush=True)
        model_result = {}
        cv_preds = np.zeros_like(y_sim)
        try:
            for train_idx, test_idx in kf.split(X_sim):
                pred = fit_predict(name, specs[name], X_sim[train_idx], y_sim[train_idx], X_sim[test_idx])
                cv_preds[test_idx] = pred
            model_result['in_distribution'] = all_metrics(y_sim, cv_preds)
        except Exception as e:
            model_result['in_distribution'] = {'error': str(e)}
        try:
            pred_real = fit_predict(name, specs[name], X_sim, y_sim, X_real)
            model_result['zero_shot'] = all_metrics(y_real, pred_real, naive_mae=naive_mae_real)
            model_result['zero_shot_predictions'] = pred_real.tolist()
        except Exception as e:
            model_result['zero_shot'] = {'error': str(e)}
        model_result['wall_time_s'] = time.time() - t0
        results['models'][name] = model_result
        print(f"  done in {model_result['wall_time_s']:.1f}s", flush=True)
        with open(OUT_PATH, 'w') as f:
            json.dump(results, f, indent=2)
    results['real_material_names'] = real['material_name'].tolist()
    results['real_y_true'] = y_real.tolist()
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved: {OUT_PATH}', flush=True)
if __name__ == '__main__':
    main()
