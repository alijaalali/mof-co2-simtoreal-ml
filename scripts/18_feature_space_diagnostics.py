import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import rbf_kernel
import umap
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data'
SIM_PATH = DATA_DIR / 'simulated_hmof_co2_dataset_features.csv'
REAL_PATH = DATA_DIR / 'real_co2_dataset_features.csv'
OUT_PATH = DATA_DIR / 'feature_space_diagnostics.json'
RNG = np.random.default_rng(39)
META_COLS = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}

def feat_cols(df):
    return [c for c in df.columns if c not in META_COLS]

def mmd_rbf(X, Y, gamma=None):
    if gamma is None:
        combined = np.vstack([X, Y])
        idx = RNG.choice(len(combined), size=min(500, len(combined)), replace=False)
        sub = combined[idx]
        sq_dists = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
        gamma = 1.0 / (2 * np.median(sq_dists[sq_dists > 0]))
    Kxx = rbf_kernel(X, X, gamma=gamma)
    Kyy = rbf_kernel(Y, Y, gamma=gamma)
    Kxy = rbf_kernel(X, Y, gamma=gamma)
    m, n = (len(X), len(Y))
    return float(Kxx.sum() / (m * m) + Kyy.sum() / (n * n) - 2 * Kxy.sum() / (m * n))

def main():
    sim = pd.read_csv(SIM_PATH)
    real = pd.read_csv(REAL_PATH)
    cols = [c for c in feat_cols(sim) if c in feat_cols(real)]
    sim = sim.dropna(subset=cols).reset_index(drop=True)
    real = real.dropna(subset=cols).reset_index(drop=True)
    X_sim_full = sim[cols].values.astype(float)
    X_real = real[cols].values.astype(float)
    scaler = StandardScaler().fit(X_sim_full)
    X_sim_s = scaler.transform(X_sim_full)
    X_real_s = scaler.transform(X_real)
    out = {}
    print('Running UMAP...', flush=True)
    n_sim_sub = min(5000, len(X_sim_s))
    sim_idx = RNG.choice(len(X_sim_s), size=n_sim_sub, replace=False)
    combined = np.vstack([X_sim_s[sim_idx], X_real_s])
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=39)
    embedding = reducer.fit_transform(combined)
    out['umap'] = {'sim_xy': embedding[:n_sim_sub].tolist(), 'real_xy': embedding[n_sim_sub:].tolist(), 'real_material_names': real['material_name'].tolist(), 'n_sim_subsampled': int(n_sim_sub)}
    print('  UMAP done.', flush=True)
    print('Computing MMD...', flush=True)
    n_sub = min(1500, len(X_sim_s), len(X_real_s))
    idx_sim = RNG.choice(len(X_sim_s), size=n_sub, replace=False)
    mmd_sim_real = mmd_rbf(X_sim_s[idx_sim[:min(n_sub, len(X_real_s))]] if n_sub > len(X_real_s) else X_sim_s[idx_sim], X_real_s)
    idx_sim_a = RNG.choice(len(X_sim_s), size=n_sub, replace=False)
    remaining = np.setdiff1d(np.arange(len(X_sim_s)), idx_sim_a)
    idx_sim_b = RNG.choice(remaining, size=min(n_sub, len(remaining)), replace=False)
    mmd_sim_null = mmd_rbf(X_sim_s[idx_sim_a], X_sim_s[idx_sim_b])
    out['mmd'] = {'sim_vs_real': round(mmd_sim_real, 5), 'sim_vs_sim_null_baseline': round(mmd_sim_null, 5), 'ratio_to_null': round(mmd_sim_real / mmd_sim_null, 3) if mmd_sim_null > 0 else None, 'n_subsample': n_sub}
    print(f"  MMD(sim, real) = {mmd_sim_real:.5f}; null baseline MMD(sim, sim-held-out) = {mmd_sim_null:.5f}; ratio = {out['mmd']['ratio_to_null']}", flush=True)
    print('Computing applicability-domain k-NN distances...', flush=True)
    nn = NearestNeighbors(n_neighbors=5).fit(X_sim_s)
    dists, _ = nn.kneighbors(X_real_s)
    mean_knn_dist = dists.mean(axis=1)
    out['applicability_domain'] = {'mean_knn5_distance': mean_knn_dist.tolist(), 'real_material_names': real['material_name'].tolist()}
    print('  k-NN distances done.', flush=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f)
    print(f'\nSaved feature-space diagnostics to {OUT_PATH}')
if __name__ == '__main__':
    main()
