"""
Uncertainty-calibration (coverage) check for GaussianProcess's own native
predictive standard deviation. The core benchmark saves only point
predictions, so this script performs its own independent refit (same
3,000-row training subsample convention used elsewhere for this model)
and extracts `return_std=True` for the 43 real zero-shot materials.

Nominal confidence levels: 50/68/80/90/95%. Prediction interval at level
c: y_pred +/- z_c * sigma_pred, both computed in log1p space (where the
model is actually fit) then inverted back to mmol/g; empirical coverage
is the fraction of the 43 real materials whose true value falls inside
that interval.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
SIM_PATH = DATA_DIR / "simulated_hmof_co2_dataset_features.csv"
REAL_PATH = DATA_DIR / "real_co2_dataset_features.csv"
OUT_PATH = DATA_DIR / "gp_calibration_results.json"

SEED = 39
SUBSAMPLE_N = 3000
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
CONFIDENCE_LEVELS = [0.50, 0.68, 0.80, 0.90, 0.95]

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

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_sim), size=SUBSAMPLE_N, replace=False)
    Xtr, ytr = X_sim[idx], y_sim[idx]

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xreal_s = scaler.transform(X_real)

    gp = GaussianProcessRegressor(kernel=1.0 * RBF(1.0), random_state=SEED)
    gp.fit(Xtr_s, np.log1p(ytr))
    pred_log, std_log = gp.predict(Xreal_s, return_std=True)
    pred_log = np.clip(pred_log, -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)

    results = {"confidence_levels": CONFIDENCE_LEVELS, "coverage": [], "n_materials": len(y_real)}
    for c in CONFIDENCE_LEVELS:
        z = norm.ppf(0.5 + c / 2)
        lo_log = pred_log - z * std_log
        hi_log = pred_log + z * std_log
        lo = np.expm1(lo_log)
        hi = np.expm1(np.clip(hi_log, -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX))
        inside = (y_real >= lo) & (y_real <= hi)
        empirical = float(inside.mean())
        results["coverage"].append({"nominal": c, "empirical": round(empirical, 4)})
        print(f"nominal={c:.2f}  empirical={empirical:.4f}  ({int(inside.sum())}/{len(y_real)} materials)")

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved GP calibration results to {OUT_PATH}")


if __name__ == "__main__":
    main()
