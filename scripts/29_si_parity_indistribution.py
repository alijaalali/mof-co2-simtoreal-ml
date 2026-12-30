import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
mz = importlib.import_module('10_model_zoo')
from plot_common import read_json, savefig, model_label, category, CATEGORY_COLORS, DATA_DIR
SEED = 39
SUBSAMPLE_N = 20000
LOG1P_PRED_CLIP_MAX = np.log1p(100.0)
TARGET_COL = 'co2_uptake_0p15bar_mmol_g'

def magpie_feature_cols(df):
    meta_cols = {'material_name', 'hashkey', 'mofxdb_id', 'composition_reduced_formula', 'composition_formula', 'n_elements', 'composition_source', 'source_doi', 'co2_uptake_0p15bar_mmol_g', 'co2_uptake_0p15bar_temperature_K', 'co2_uptake_extrapolated', 'n_isotherms_available', 'n_isotherms_bracketing_1bar', 'lcd', 'pld', 'void_fraction', 'surface_area_m2g', 'surface_area_m2cm3'}
    return [c for c in df.columns if c not in meta_cols]

def main():
    sim = pd.read_csv(os.path.join(DATA_DIR, 'simulated_hmof_co2_dataset_features.csv'))
    feat_cols = magpie_feature_cols(sim)
    sim = sim.dropna(subset=feat_cols + [TARGET_COL])
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(sim), size=min(SUBSAMPLE_N, len(sim)), replace=False)
    sub = sim.iloc[idx]
    X = sub[feat_cols].values.astype(float)
    y = sub[TARGET_COL].values.astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    specs = {}
    for name, s in mz.all_model_specs().items():
        specs[name] = dict(s)
    classical = mz.make_models()
    for name in classical:
        specs[name]['needs_scaling_tuple'] = (None, specs[name]['needs_scaling'])
    for name in mz.make_neural_models():
        specs[name]['needs_scaling_tuple'] = (None, False)
    results = {}
    for name in mz.all_model_specs():
        t0 = time.time()
        spec = specs[name]
        needs_scaling = spec['needs_scaling_tuple'][1]
        slow = spec['slow']
        sub_n = mz.SLOW_MODEL_SUBSAMPLE.get(name)
        Xtr_m, ytr_m = (Xtr, ytr)
        if slow and sub_n and (len(Xtr_m) > sub_n):
            sidx = rng.choice(len(Xtr_m), size=sub_n, replace=False)
            Xtr_m, ytr_m = (Xtr_m[sidx], ytr_m[sidx])
        if needs_scaling:
            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(Xtr_m)
            Xte_s = scaler.transform(Xte)
        else:
            Xtr_s, Xte_s = (Xtr_m, Xte)
        model = mz.build(name)
        model.fit(Xtr_s, np.log1p(ytr_m))
        pred_log = model.predict(Xte_s)
        pred_log = np.clip(pred_log, -LOG1P_PRED_CLIP_MAX, LOG1P_PRED_CLIP_MAX)
        pred = np.expm1(pred_log)
        ss_res = np.sum((yte - pred) ** 2)
        ss_tot = np.sum((yte - np.mean(yte)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
        results[name] = {'y_true': yte.tolist(), 'y_pred': pred.tolist(), 'R2': r2}
        print(f'  {name}: R2={r2:.3f} ({time.time() - t0:.1f}s)', flush=True)
    import json
    with open(os.path.join(DATA_DIR, 'si_indistribution_holdout_predictions.json'), 'w') as f:
        json.dump(results, f)
    print('Saved si_indistribution_holdout_predictions.json')
    import matplotlib.pyplot as plt
    names = sorted(results.keys(), key=lambda n: -(results[n]['R2'] if results[n]['R2'] is not None else -999))
    n = len(names)
    ncols = 4
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.6 * nrows))
    axes = axes.flatten()
    yte_arr = np.array(yte)
    lim = max(yte_arr.max(), 6) * 1.15
    for i, name in enumerate(names):
        ax = axes[i]
        yt = np.array(results[name]['y_true'])
        yp = np.clip(np.array(results[name]['y_pred']), 0, 20)
        ax.scatter(yt, yp, s=12, color='black', alpha=0.5, linewidth=0)
        ax.plot([0, lim], [0, lim], 'k--', lw=0.8, color='#b2182b')
        r2 = results[name]['R2']
        ax.set_title(f'{model_label(name)}\n$R^2$={r2:.2f}' if abs(r2) < 5 else f'{model_label(name)}\n$R^2$={r2:.1e}', fontsize=9.5)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, 20 if yp.max() > lim else lim)
        ax.tick_params(labelsize=7.5)
    for j in range(n, len(axes)):
        axes[j].axis('off')
    fig.supxlabel('Simulated CO$_2$ uptake at 0.15 bar (mmol/g), held-out 20% split', fontsize=12)
    fig.supylabel('Model-predicted CO$_2$ uptake (mmol/g, clipped at 20)', fontsize=12)
    fig.tight_layout()
    savefig(fig, 'SI_fig2_parity_indistribution.png')
if __name__ == '__main__':
    main()
