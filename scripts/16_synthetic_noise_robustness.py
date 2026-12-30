"""
Synthetic training-label-noise robustness check: additive Gaussian noise
in log1p-target space, injected into the simulated TRAINING labels only.
Evaluation scores the zero-shot real-material predictions against the
true, un-noised targets.

Scope: all 24 benchmarked model families, zero-shot protocol only (the
in-distribution accuracy under label noise is not reported downstream,
so it is not computed here).

Noise levels (std of injected Gaussian noise, log1p space): 0.0, 0.25, 0.5
-- 0.5 is a substantial fraction of the target's own log1p-space spread
(sim-side log1p(uptake) ranges roughly 0-3.15; std 0.5 is a real,
meaningful corruption, not a token perturbation).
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
OUT_PATH = DATA_DIR / "noise_robustness_results.json"

SEED = 39
RNG = np.random.default_rng(SEED)
NOISE_LEVELS = [0.0, 0.25, 0.5]
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)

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


def fit_predict(name, X_train, y_train_log, X_eval, rng):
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
        Xtr_s = scaler.transform(Xtr)
        Xev_s = scaler.transform(X_eval)
    else:
        Xtr_s, Xev_s = Xtr, X_eval

    model = mz.build(name)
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

    y_sim_log_true = np.log1p(y_sim)

    models = list(mz.all_model_specs().keys())
    results = {}
    for name in models:
        results[name] = []
        for noise_std in NOISE_LEVELS:
            t0 = time.time()
            try:
                rng = np.random.default_rng(SEED + int(noise_std * 1000))
                noise = rng.normal(0, noise_std, size=len(y_sim_log_true)) if noise_std > 0 else np.zeros_like(y_sim_log_true)
                y_sim_log_noised = y_sim_log_true + noise

                pred_real = fit_predict(name, X_sim, y_sim_log_noised, X_real, rng)
                zero_shot_r2 = r2(y_real, pred_real)

                elapsed = time.time() - t0
                print(f"  {name:20s} noise_std={noise_std:.2f}  zero-shot R2={zero_shot_r2:.4f}  ({elapsed:.1f}s)", flush=True)
                results[name].append({"noise_std": noise_std, "zero_shot_R2": round(zero_shot_r2, 4),
                                       "elapsed_sec": round(elapsed, 1)})
            except Exception as e:
                print(f"  {name:20s} noise_std={noise_std:.2f}  FAILED: {e}", flush=True)
                results[name].append({"noise_std": noise_std, "error": str(e)})
        with open(OUT_PATH, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved noise-robustness results to {OUT_PATH}")


if __name__ == "__main__":
    main()
