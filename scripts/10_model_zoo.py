import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
SEED = 39
SLOW_MODEL_SUBSAMPLE = {'SVM': 8000, 'GaussianProcess': 3000}
HEADLINE_MODELS = ['RandomForest', 'ExtraTrees', 'Bagging', 'XGBoost', 'MLP']

def make_models():
    return {'RandomForest': (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False), 'ExtraTrees': (ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False), 'GradientBoosting': (GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=SEED), False), 'HistGradientBoosting': (HistGradientBoostingRegressor(random_state=SEED), False), 'XGBoost': (XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1), False), 'LightGBM': (LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1, verbosity=-1), False), 'CatBoost': (CatBoostRegressor(n_estimators=300, random_state=SEED, verbose=False, thread_count=-1), False), 'AdaBoost': (AdaBoostRegressor(n_estimators=150, random_state=SEED), False), 'Bagging': (BaggingRegressor(n_estimators=75, random_state=SEED, n_jobs=-1), False), 'DecisionTree': (DecisionTreeRegressor(max_depth=12, random_state=SEED), False), 'LinearRegression': (LinearRegression(), True), 'Ridge': (Ridge(alpha=1.0, random_state=SEED), True), 'SGDRegressor': (SGDRegressor(random_state=SEED, max_iter=2000), True), 'PLSRegression': (PLSRegression(n_components=10), True), 'PolynomialRegression': (make_pipeline(PolynomialFeatures(2), LinearRegression()), True), 'BayesianRidge': (BayesianRidge(), True), 'SVM': (SVR(kernel='rbf'), True, True), 'KNeighbors': (KNeighborsRegressor(n_neighbors=9, n_jobs=-1), True), 'GaussianProcess': (GaussianProcessRegressor(kernel=1.0 * RBF(1.0), random_state=SEED), True, True), 'MLP': (MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=1000, random_state=SEED), True)}

class ResidualMLPNet(nn.Module):

    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.out = nn.Linear(hidden, 1)
        self.act = nn.ReLU()

    def forward(self, x):
        h = self.act(self.inp(x))
        h = h + self.block1(h)
        h = self.act(h)
        h = h + self.block2(h)
        h = self.act(h)
        return self.out(h).squeeze(-1)

class TabTransformerNet(nn.Module):

    def __init__(self, n_in, n_tokens=8, d_model=32, n_heads=4):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.token_proj = nn.Linear(n_in, n_tokens * d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(n_tokens * d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        b = x.shape[0]
        tokens = self.token_proj(x).view(b, self.n_tokens, self.d_model)
        attn_out, _ = self.attn(tokens, tokens, tokens)
        tokens = self.norm(tokens + attn_out)
        return self.head(tokens.reshape(b, -1)).squeeze(-1)

class TabCNNNet(nn.Module):

    def __init__(self, n_in, channels=16):
        super().__init__()
        self.conv1 = nn.Conv1d(1, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveAvgPool1d(16)
        self.head = nn.Sequential(nn.Linear(channels * 16, 64), nn.ReLU(), nn.Linear(64, 1))
        self.act = nn.ReLU()

    def forward(self, x):
        h = x.unsqueeze(1)
        h = self.act(self.conv1(h))
        h = self.act(self.conv2(h))
        h = self.pool(h)
        return self.head(h.flatten(1)).squeeze(-1)

class WideAndDeepNet(nn.Module):

    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.wide = nn.Linear(n_in, 1)
        self.deep = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return (self.wide(x) + self.deep(x)).squeeze(-1)

class TorchRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, net_cls, net_kwargs=None, epochs=100, lr=0.001, batch_size=256):
        self.net_cls = net_cls
        self.net_kwargs = net_kwargs or {}
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size

    def fit(self, X, y):
        torch.manual_seed(SEED)
        n_in = X.shape[1]
        self.net_ = self.net_cls(n_in, **self.net_kwargs)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
        yt = torch.tensor(np.asarray(y), dtype=torch.float32)
        n = len(Xt)
        self.net_.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                pred = self.net_(Xt[idx])
                loss = loss_fn(pred, yt[idx])
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        self.net_.eval()
        with torch.no_grad():
            Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
            out = []
            for i in range(0, len(Xt), 16384):
                out.append(self.net_(Xt[i:i + 16384]))
            return torch.cat(out).numpy()

def make_neural_models():
    return {'ResidualMLP': TorchRegressor(ResidualMLPNet, {'hidden': 64}), 'TabTransformer': TorchRegressor(TabTransformerNet, {'n_tokens': 8, 'd_model': 32, 'n_heads': 4}), 'TabCNN': TorchRegressor(TabCNNNet, {'channels': 16}), 'WideAndDeep': TorchRegressor(WideAndDeepNet, {'hidden': 64})}

def all_model_specs():
    specs = {}
    for name, spec in make_models().items():
        needs_scaling = spec[1]
        slow = len(spec) > 2 and spec[2]
        specs[name] = {'needs_scaling': needs_scaling, 'slow': slow}
    for name in make_neural_models():
        specs[name] = {'needs_scaling': False, 'slow': False}
    return specs

def build(name):
    classical = make_models()
    if name in classical:
        return classical[name][0]
    neural = make_neural_models()
    return neural[name]
if __name__ == '__main__':
    specs = all_model_specs()
    print(f'Total models: {len(specs)}')
    for name, spec in specs.items():
        print(f'  {name}: {spec}')
