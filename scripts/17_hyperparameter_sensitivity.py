"""
Hyperparameter/capacity-sensitivity sweep: one genuine capacity
hyperparameter varied per model, 3 grid values (2 for
PolynomialRegression, capped on memory grounds -- see its own grid entry
below), zero-shot protocol only (in-distribution accuracy under capacity
tuning is not reported downstream, so it is not computed here).

Seven models are explicitly excluded, not silently skipped, each for a
stated, principled reason:
  - LinearRegression: ordinary least squares has no capacity
    hyperparameter to trade against at all.
  - BayesianRidge: its regularization strength is fit automatically by
    evidence maximization, not a user-set capacity knob.
  - GaussianProcess: its RBF kernel length-scale/noise level are
    optimized internally via marginal-likelihood maximization at fit
    time, not a single swept capacity hyperparameter in the same sense
    as e.g. a tree count.
  - ResidualMLP, TabTransformer, TabCNN, WideAndDeep (the four torch
    neural architectures): each has a real capacity knob (hidden width /
    channel count), but refitting all four at three grid points each
    would add several more hours on top of an already multi-hour sweep
    for the other 17 models; their own seed-to-seed stability is already
    covered across all 24 models by script 13's robustness check, which
    is the more central diagnostic for these specific architectures.
"""
import sys
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
mz = importlib.import_module("10_model_zoo")

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
SIM_PATH = DATA_DIR / "simulated_hmof_co2_dataset_features.csv"
REAL_PATH = DATA_DIR / "real_co2_dataset_features.csv"
OUT_PATH = DATA_DIR / "hyperparam_sensitivity_results.json"

SEED = 39
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
EXCLUDED_NO_HYPERPARAM = {
    "LinearRegression": "ordinary least squares has no capacity hyperparameter",
    "BayesianRidge": "regularization strength is auto-tuned by evidence maximization",
    "GaussianProcess": "kernel hyperparameters are auto-optimized at fit time",
    "ResidualMLP": "prohibitive combined refit cost; seed-stability already covered in script 13",
    "TabTransformer": "prohibitive combined refit cost; seed-stability already covered in script 13",
    "TabCNN": "prohibitive combined refit cost; seed-stability already covered in script 13",
    "WideAndDeep": "prohibitive combined refit cost; seed-stability already covered in script 13",
}


def poly_model(degree):
    return make_pipeline(PolynomialFeatures(degree), LinearRegression())


GRIDS = {
    "RandomForest": ("n_estimators", [50, 150, 300]),
    "ExtraTrees": ("n_estimators", [50, 150, 300]),
    "GradientBoosting": ("n_estimators", [50, 150, 300]),
    "HistGradientBoosting": ("max_iter", [50, 150, 300]),
    "XGBoost": ("n_estimators", [50, 150, 300]),
    "LightGBM": ("n_estimators", [50, 150, 300]),
    "CatBoost": ("n_estimators", [50, 150, 300]),
    "AdaBoost": ("n_estimators", [50, 100, 200]),
    "Bagging": ("n_estimators", [20, 50, 100]),
    "DecisionTree": ("max_depth", [4, 12, 24]),
    "Ridge": ("alpha", [10.0, 1.0, 0.1]),
    "SGDRegressor": ("alpha", [0.001, 0.0001, 0.00001]),
    "PLSRegression": ("n_components", [3, 10, 20]),
    "PolynomialRegression": ("degree", [1, 2]),
    "SVM": ("C", [0.1, 1.0, 10.0]),
    "KNeighbors": ("n_neighbors", [3, 9, 21]),
    "MLP": ("hidden_layer_sizes", [(32, 32), (64, 64), (128, 128)]),
}

META_COLS = {
    "material_name", "hashkey", "mofxdb_id", "composition_reduced_formula",
    "composition_formula", "n_elements", "composition_source", "source_doi",
    "co2_uptake_0p15bar_mmol_g", "co2_uptake_0p15bar_temperature_K",
    "co2_uptake_extrapolated", "n_isotherms_available",
    "n_isotherms_bracketing_1bar", "lcd", "pld", "void_fraction",
    "surface_area_m2g", "surface_area_m2cm3",
}


def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else None


def build_at(name, param_name, val):
    if name == "PolynomialRegression":
        return poly_model(val)
    model = mz.build(name)
    model.set_params(**{param_name: val})
    return model


def fit_predict(name, param_name, val, X_train, y_train_log, X_eval, rng):
    specs = mz.all_model_specs()
    needs_scaling = specs[name]["needs_scaling"]
    slow = specs[name]["slow"]
    sub_n = mz.SLOW_MODEL_SUBSAMPLE.get(name)

    Xtr, ytr = X_train, y_train_log
    if slow and sub_n and len(Xtr) > sub_n:
        idx = rng.choice(len(Xtr), size=sub_n, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    if needs_scaling:
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xev_s = scaler.transform(Xtr), scaler.transform(X_eval)
    else:
        Xtr_s, Xev_s = Xtr, X_eval

    model = build_at(name, param_name, val)
    model.fit(Xtr_s, ytr)
    pred_log = np.clip(model.predict(Xev_s), -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    return np.expm1(pred_log)


def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols + ["co2_uptake_0p15bar_mmol_g"]).reset_index(drop=True)
    real = real.dropna(subset=cols + ["co2_uptake_0p15bar_mmol_g"]).reset_index(drop=True)

    X_sim = sim[cols].values.astype(float)
    y_sim = sim["co2_uptake_0p15bar_mmol_g"].values.astype(float)
    X_real = real[cols].values.astype(float)
    y_real = real["co2_uptake_0p15bar_mmol_g"].values.astype(float)
    y_sim_log = np.log1p(y_sim)

    print(f"Excluded (stated reason each): {EXCLUDED_NO_HYPERPARAM}", flush=True)

    results = {"excluded": EXCLUDED_NO_HYPERPARAM}
    for name, (param_name, values) in GRIDS.items():
        results[name] = {"param_name": param_name, "grid": []}
        for val in values:
            t0 = time.time()
            try:
                rng = np.random.default_rng(SEED)
                pred_real = fit_predict(name, param_name, val, X_sim, y_sim_log, X_real, rng)
                zero_shot_r2 = r2(y_real, pred_real)
                elapsed = time.time() - t0
                val_label = val if not isinstance(val, tuple) else val[0]
                print(f"  {name:20s} {param_name}={val}  zero-shot R2={zero_shot_r2:.4f}  ({elapsed:.1f}s)", flush=True)
                results[name]["grid"].append({"value": val_label, "zero_shot_R2": round(zero_shot_r2, 4),
                                               "elapsed_sec": round(elapsed, 1)})
            except Exception as e:
                print(f"  {name:20s} {param_name}={val}  FAILED: {e}", flush=True)
                results[name]["grid"].append({"value": str(val), "error": str(e)})
        with open(OUT_PATH, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved hyperparameter-sensitivity results to {OUT_PATH}")


if __name__ == "__main__":
    main()
