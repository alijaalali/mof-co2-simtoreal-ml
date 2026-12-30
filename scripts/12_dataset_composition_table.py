import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parent.parent
REAL_PATH = BASE / 'data' / 'real_co2_dataset_features.csv'
SIM_PATH = BASE / 'data' / 'simulated_hmof_co2_dataset_features.csv'
OUT_PATH = BASE / 'data' / 'dataset_composition_table.json'

def gini(counts):
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)

def metal_of_formula(formula):
    import re
    COMMON_METALS = {'Zn', 'Cu', 'Zr', 'Al', 'Fe', 'Co', 'Ni', 'Cr', 'Mn', 'Cd', 'Mg', 'Ca', 'La', 'Ce', 'Y', 'In', 'Ga', 'Sc', 'Ti', 'V', 'Nb', 'Mo', 'W', 'Pb', 'Bi', 'Ag', 'Au', 'Pt', 'Pd', 'Sn', 'Sr', 'Ba', 'Na', 'K', 'Li', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'U', 'Th', 'Hf', 'Ta', 'Re', 'Ru', 'Rh', 'Ir', 'Os', 'Mn'}
    tokens = re.findall('[A-Z][a-z]?', str(formula))
    for t in tokens:
        if t in COMMON_METALS:
            return t
    return tokens[0] if tokens else 'Unknown'

def real_side_table(df):
    n_rows = len(df)
    n_formulas = df['composition_reduced_formula'].nunique()
    doi_counts = df['source_doi'].value_counts()
    n_sources = doi_counts.shape[0]
    single_row_sources = int((doi_counts == 1).sum())
    metals = df['composition_reduced_formula'].apply(metal_of_formula)
    metal_counts = metals.value_counts()
    return {'label': 'Real (NIST ISODB, zero-shot test set)', 'n_rows': int(n_rows), 'n_distinct_compositions': int(n_formulas), 'n_distinct_source_papers': int(n_sources), 'n_single_record_source_papers': single_row_sources, 'gini_source_paper_concentration': round(gini(doi_counts.values), 4), 'n_distinct_metals': int(metal_counts.shape[0]), 'gini_metal_concentration': round(gini(metal_counts.values), 4), 'top5_metals': metal_counts.head(5).to_dict(), 'top5_source_papers_by_n_rows': doi_counts.head(5).to_dict(), 'co2_uptake_mmol_g_min': round(float(df['co2_uptake_0p15bar_mmol_g'].min()), 3), 'co2_uptake_mmol_g_max': round(float(df['co2_uptake_0p15bar_mmol_g'].max()), 3), 'co2_uptake_mmol_g_median': round(float(df['co2_uptake_0p15bar_mmol_g'].median()), 3), 'n_extrapolated_uptake': int(df['co2_uptake_extrapolated'].sum()) if 'co2_uptake_extrapolated' in df else None}

def sim_side_table(df):
    n_rows = len(df)
    n_formulas = df['composition_reduced_formula'].nunique()
    formula_counts = df['composition_reduced_formula'].value_counts()
    metals = df['composition_reduced_formula'].apply(metal_of_formula)
    metal_counts = metals.value_counts()
    return {'label': 'Simulated (hMOF via MOFX-DB, training pool)', 'n_rows': int(n_rows), 'n_distinct_compositions': int(n_formulas), 'gini_formula_concentration': round(gini(formula_counts.values), 4), 'n_distinct_metals': int(metal_counts.shape[0]), 'gini_metal_concentration': round(gini(metal_counts.values), 4), 'top5_metals': metal_counts.head(5).to_dict(), 'co2_uptake_mmol_g_min': round(float(df['co2_uptake_0p15bar_mmol_g'].min()), 3), 'co2_uptake_mmol_g_max': round(float(df['co2_uptake_0p15bar_mmol_g'].max()), 3), 'co2_uptake_mmol_g_median': round(float(df['co2_uptake_0p15bar_mmol_g'].median()), 3)}

def main():
    real = pd.read_csv(REAL_PATH)
    sim = pd.read_csv(SIM_PATH)
    rows = [sim_side_table(sim), real_side_table(real)]
    for r in rows:
        print(f"\n{r['label']}")
        for k, v in r.items():
            if k != 'label':
                print(f'  {k}: {v}')
    with open(OUT_PATH, 'w') as f:
        json.dump(rows, f, indent=2)
    print(f'\nSaved dataset-composition table to {OUT_PATH}')
if __name__ == '__main__':
    main()
