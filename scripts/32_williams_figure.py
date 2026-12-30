import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import read_json, savefig, model_label
import matplotlib.pyplot as plt
import numpy as np

def main():
    d = read_json('williams_leverage_results.json')
    leverage = np.array(d['leverage'])
    h_star = d['h_star']
    models = ['RandomForest', 'AdaBoost', 'LinearRegression']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    handles = None
    for ax, name in zip(axes, models):
        resid = np.array(d['models'][name]['standardized_residual'])
        resid_disp = np.clip(resid, -10, 10)
        h_scatter = ax.scatter(leverage, resid_disp, s=30, color='black', alpha=1.0, linewidth=0, label='Real material')
        h_band = ax.axhline(3, color='#b2182b', lw=1.0, ls='--', label='$\\pm3\\sigma$ residual band')
        ax.axhline(-3, color='#b2182b', lw=1.0, ls='--')
        h_lev = ax.axvline(h_star, color='#2166ac', lw=1.0, ls='--', label='Leverage warning $h^*$')
        handles = [h_scatter, h_band, h_lev]
        n_lev = d['models'][name]['n_outside_leverage_threshold']
        n_res = d['models'][name]['n_outside_residual_band']
        ax.set_xlabel('Leverage $h_{ii}$')
        ax.set_ylabel('Standardized residual' + (' (clipped at $\\pm10$)' if name == 'LinearRegression' else ''))
        ax.set_title(f'{model_label(name)}\n{n_lev}/43 beyond $h^*$, {n_res}/43 beyond $\\pm3\\sigma$', fontsize=10.5)
    axes[-1].legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    fig.suptitle(f"Williams applicability-domain plot ($h^*$={h_star:.4f}, {d['n_train']:,} training rows, {d['n_features']} features)", y=1.04)
    fig.tight_layout()
    savefig(fig, 'fig13_williams_leverage.png')
if __name__ == '__main__':
    main()
