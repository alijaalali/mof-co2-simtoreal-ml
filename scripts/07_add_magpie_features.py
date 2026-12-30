from pathlib import Path
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

def add_magpie(df, formula_col='composition_formula'):
    ep = ElementProperty.from_preset('magpie')
    feat_names = ep.feature_labels()
    comps = df[formula_col].apply(lambda f: Composition(f))
    feats = comps.apply(ep.featurize)
    feat_df = pd.DataFrame(feats.tolist(), columns=feat_names, index=df.index)
    return pd.concat([df, feat_df], axis=1)

def main():
    real = pd.read_csv(DATA_DIR / 'real_co2_dataset.csv')
    sim = pd.read_csv(DATA_DIR / 'simulated_hmof_co2_dataset.csv')
    print(f'Real dataset: {len(real)} rows, adding Magpie features...')
    real_feat = add_magpie(real)
    real_feat.to_csv(DATA_DIR / 'real_co2_dataset_features.csv', index=False)
    print(f'Simulated dataset: {len(sim)} rows, adding Magpie features...')
    sim_feat = add_magpie(sim)
    sim_feat.to_csv(DATA_DIR / 'simulated_hmof_co2_dataset_features.csv', index=False)
    print('Done.')
    print(f'Real: {real_feat.shape}, Simulated: {sim_feat.shape}')
if __name__ == '__main__':
    main()
