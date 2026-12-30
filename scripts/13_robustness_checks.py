"""
Robustness/seed-stability check on the zero-shot sim-to-real collapse
finding from the core benchmark: is the result stable across random
seeds, or a fluke of one particular seed?

Scope: all 24 benchmarked model families. One documented exception:
PolynomialRegression is refit once, not five times -- it is a purely
deterministic ordinary-least-squares fit on a fixed (non-subsampled)
polynomial expansion with no random_state-dependent behavior at all, so
refitting it five times would reproduce an identical result five times;
the same value is reported for every seed slot.

5 seeds: 0, 1, 2, 39, 100. Slow models (SVM, GaussianProcess) reuse the
same disclosed subsample sizes as the core benchmark
(mz.SLOW_MODEL_SUBSAMPLE), with the subsample draw itself reseeded per
seed so the check also captures subsample-draw sensitivity, not just
model-fit sensitivity.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
mz = importlib.import_module("10_model_zoo")

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
SIM_PATH = DATA_DIR / "simulated_hmof_co2_dataset_features.csv"
REAL_PATH = DATA_DIR / "real_co2_dataset_features.csv"
OUT_PATH = DATA_DIR / "robustness_check_results.json"

SEEDS = [0, 1, 2, 39, 100]
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
DETERMINISTIC_SINGLE_FIT = {"PolynomialRegression"}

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


def all_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4) if r2 is not None else None}


def build_seeded(name, seed):
    """Build a fresh estimator for `name`, with its own random_state (where
    the estimator accepts one) overridden to `seed`, reusing 10_model_zoo's
    real architecture/hyperparameters -- never a re-derived, parallel copy."""
    model = mz.build(name)
    if hasattr(model, "random_state"):
        try:
            model.set_params(random_state=seed)
        except Exception:
            pass
    return model


def fit_predict(name, seed, X_train, y_train, X_test, rng):
    specs = mz.all_model_specs()
    needs_scaling = specs[name]["needs_scaling"]
    slow = specs[name]["slow"]
    sub_n = mz.SLOW_MODEL_SUBSAMPLE.get(name)

    Xtr, ytr = X_train, y_train
    if slow and sub_n and len(Xtr) > sub_n:
        idx = rng.choice(len(Xtr), size=sub_n, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    if needs_scaling:
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(X_test)
    else:
        Xtr_s, Xte_s = Xtr, X_test

    model = build_seeded(name, seed)
    model.fit(Xtr_s, np.log1p(ytr))
    pred_log = model.predict(Xte_s)
    pred_log = np.clip(pred_log, -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
    return np.expm1(pred_log)


def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols + ["co2_uptake_0p15bar_mmol_g"])
    real = real.dropna(subset=cols + ["co2_uptake_0p15bar_mmol_g"])

    X_sim = sim[cols].values.astype(float)
    y_sim = sim["co2_uptake_0p15bar_mmol_g"].values.astype(float)
    X_real = real[cols].values.astype(float)
    y_real = real["co2_uptake_0p15bar_mmol_g"].values.astype(float)

    models = list(mz.all_model_specs().keys())
    results = {"seeds_used": SEEDS, "deterministic_single_fit": sorted(DETERMINISTIC_SINGLE_FIT), "per_model": {}}

    for name in models:
        t0 = time.time()
        per_seed = {}
        if name in DETERMINISTIC_SINGLE_FIT:
            rng = np.random.default_rng(SEEDS[0])
            pred = fit_predict(name, SEEDS[0], X_sim, y_sim, X_real, rng)
            m = all_metrics(y_real, pred)
            for seed in SEEDS:
                per_seed[str(seed)] = m
        else:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                pred = fit_predict(name, seed, X_sim, y_sim, X_real, rng)
                per_seed[str(seed)] = all_metrics(y_real, pred)
        r2s = np.array([v["R2"] for v in per_seed.values() if v["R2"] is not None])
        summary = {
            "per_seed": per_seed,
            "R2_mean": round(float(r2s.mean()), 4),
            "R2_std": round(float(r2s.std()), 4),
            "R2_range": round(float(r2s.max() - r2s.min()), 4),
            "all_negative": bool((r2s < 0).all()),
        }
        results["per_model"][name] = summary
        print(f"{name}: R2 mean={summary['R2_mean']}, std={summary['R2_std']}, "
              f"all_negative={summary['all_negative']} ({time.time()-t0:.1f}s)", flush=True)
        with open(OUT_PATH, "w") as f:
            json.dump(results, f, indent=2)

    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
