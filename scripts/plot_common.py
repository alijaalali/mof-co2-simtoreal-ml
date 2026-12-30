import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 13, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.grid': False})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')
FIGDIR = os.path.join(ROOT, 'figures')
os.makedirs(FIGDIR, exist_ok=True)
MODEL_CATEGORY = {'RandomForest': 'Tree/Ensemble', 'ExtraTrees': 'Tree/Ensemble', 'Bagging': 'Tree/Ensemble', 'DecisionTree': 'Tree/Ensemble', 'GradientBoosting': 'Boosting', 'HistGradientBoosting': 'Boosting', 'XGBoost': 'Boosting', 'LightGBM': 'Boosting', 'CatBoost': 'Boosting', 'AdaBoost': 'Boosting', 'LinearRegression': 'Linear/Probabilistic', 'Ridge': 'Linear/Probabilistic', 'SGDRegressor': 'Linear/Probabilistic', 'PLSRegression': 'Linear/Probabilistic', 'PolynomialRegression': 'Linear/Probabilistic', 'BayesianRidge': 'Linear/Probabilistic', 'SVM': 'Kernel/Instance', 'KNeighbors': 'Kernel/Instance', 'GaussianProcess': 'Kernel/Instance', 'MLP': 'Neural network', 'ResidualMLP': 'Neural network', 'TabTransformer': 'Neural network', 'TabCNN': 'Neural network', 'WideAndDeep': 'Neural network'}
CATEGORY_COLORS = {'Tree/Ensemble': '#fc8d62', 'Boosting': '#e78ac3', 'Linear/Probabilistic': '#8da0cb', 'Kernel/Instance': '#66c2a5', 'Neural network': '#a6d854'}
CATEGORY_MARKERS = {'Tree/Ensemble': 's', 'Boosting': '^', 'Linear/Probabilistic': 'o', 'Kernel/Instance': 'D', 'Neural network': 'P'}
MODEL_LABELS = {'RandomForest': 'Random Forest', 'ExtraTrees': 'Extra Trees', 'GradientBoosting': 'Gradient Boosting', 'HistGradientBoosting': 'Hist. Gradient Boosting', 'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM', 'CatBoost': 'CatBoost', 'AdaBoost': 'AdaBoost', 'Bagging': 'Bagging', 'DecisionTree': 'Decision Tree', 'LinearRegression': 'Linear Regression', 'Ridge': 'Ridge', 'SGDRegressor': 'SGD Regressor', 'PLSRegression': 'PLS Regression', 'PolynomialRegression': 'Polynomial Regression', 'BayesianRidge': 'Bayesian Ridge', 'SVM': 'SVM (RBF)', 'KNeighbors': 'k-Nearest Neighbors', 'GaussianProcess': 'Gaussian Process', 'MLP': 'MLP', 'ResidualMLP': 'Residual MLP', 'TabTransformer': 'TabTransformer', 'TabCNN': 'TabCNN', 'WideAndDeep': 'Wide and Deep'}

def model_label(m):
    return MODEL_LABELS.get(m, m)

def category(m):
    return MODEL_CATEGORY.get(m, 'Other')

def savefig(fig, name, directory=FIGDIR):
    path = os.path.join(directory, name)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {path}')

def read_json(name, directory=DATA_DIR):
    with open(os.path.join(directory, name)) as f:
        return json.load(f)

def panel_grid(fig, n, hspace=0.45):
    if n == 1:
        return [fig.subplots(1, 1)]
    if n == 2:
        return list(np.asarray(fig.subplots(2, 1, gridspec_kw={'hspace': hspace})).reshape(-1))
    if n % 2 == 0:
        rows = n // 2
        axes = fig.subplots(rows, 2, gridspec_kw={'hspace': hspace})
        return list(np.array(axes).reshape(-1))
    rows = n // 2 + 1
    gs = fig.add_gridspec(rows, 4, hspace=hspace)
    axes = []
    for i in range(n - 1):
        r, c = divmod(i, 2)
        axes.append(fig.add_subplot(gs[r, c * 2:c * 2 + 2]))
    axes.append(fig.add_subplot(gs[rows - 1, 1:3]))
    return axes
