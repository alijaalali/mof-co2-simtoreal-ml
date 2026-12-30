import csv
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import read_json, savefig, model_label, category, CATEGORY_COLORS
import matplotlib.pyplot as plt
import numpy as np
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

def main():
    d = read_json('cross_database_benchmark_results.json')
    models = d['models']
    with open(os.path.join(DATA_DIR, 'real_co2_dataset_features.csv')) as f:
        rows = list(csv.DictReader(f))
    y_true = np.array([float(r['co2_uptake_0p15bar_mmol_g']) for r in rows])
    names = sorted(models.keys(), key=lambda n: -models[n]['zero_shot']['R2'])
    n = len(names)
    ncols = 4
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.6 * nrows))
    axes = axes.flatten()
    lim = max(y_true.max(), 6) * 1.15
    for i, name in enumerate(names):
        ax = axes[i]
        preds = np.clip(np.array(models[name]['zero_shot_predictions']), 0, 20)
        ax.scatter(y_true, preds, s=18, color='black', alpha=0.6, linewidth=0)
        ax.plot([0, lim], [0, lim], '--', color='#b2182b', lw=0.9)
        r2 = models[name]['zero_shot']['R2']
        ax.set_title(f'{model_label(name)}\n$R^2$={r2:.2f}' if r2 > -5 else f'{model_label(name)}\n$R^2$={r2:.1e}', fontsize=9.5)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, 20 if preds.max() > lim else lim)
        ax.tick_params(labelsize=7.5)
    for j in range(n, len(axes)):
        axes[j].axis('off')
    fig.supxlabel('Real measured CO$_2$ uptake at 0.15 bar (mmol/g)', fontsize=12)
    fig.supylabel('Model-predicted CO$_2$ uptake (mmol/g, clipped at 20)', fontsize=12)
    fig.tight_layout()
    savefig(fig, 'SI_fig1_parity_all24.png')
    metric_keys = ['MAE', 'RMSE', 'R2', 'MAPE', 'SMAPE', 'MSLE', 'MASE', 'MAD']
    table_rows = []
    for name in names:
        row = {'model': name}
        for proto in ['in_distribution', 'zero_shot']:
            for mk in metric_keys:
                row[f'{proto}_{mk}'] = models[name][proto].get(mk)
        table_rows.append(row)
    import json
    with open(os.path.join(DATA_DIR, 'si_full_metric_table.json'), 'w') as f:
        json.dump(table_rows, f, indent=2)
    print(f'Saved {len(table_rows)}-row full metric table')
if __name__ == '__main__':
    main()
