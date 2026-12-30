import json
import re
import sys
from pathlib import Path
import pandas as pd
from pymatgen.core import Composition
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
m05 = import_module('05_build_real_dataset')
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
TARGET_PRESSURE_BAR = 0.15
worklist = json.load(open(DATA_DIR / 'trade_name_curation_worklist.json'))
verified_by_name = {r['name']: r['composition_formula'] for r in worklist if r['composition_status'] in ('VERIFIED', 'VERIFIED_CORRECTED') and r['composition_formula']}
isos_meta = json.load(open(DATA_DIR / 'isodb_raw' / 'isotherms_metadata.json'))
mats = json.load(open(DATA_DIR / 'isodb_raw' / 'materials_metadata.json'))
name_by_hash = {mm['hashkey']: mm['name'] for mm in mats}
co2_meta = [x for x in isos_meta if x.get('category') == 'exp' and len(x.get('adsorbates', [])) == 1 and (x['adsorbates'][0].get('InChIKey') == m05.CO2_KEY)]
by_material = {}
for meta in co2_meta:
    h = meta['adsorbent']['hashkey']
    by_material.setdefault(h, []).append(meta['filename'])
final = pd.read_csv(DATA_DIR / 'real_co2_dataset.csv')
final_names = set(final['material_name'])
results = []
for h, filenames in by_material.items():
    name = name_by_hash.get(h, '')
    if name not in final_names:
        continue
    best_uptake = None
    best_temp = None
    best_extrapolated = None
    best_fname = None
    for fname in filenames:
        path = DATA_DIR / 'isodb_raw' / 'isotherms' / f'{fname}.json'
        if not path.exists():
            continue
        iso = json.load(open(path))
        units = iso.get('adsorptionUnits')
        uptake, extrapolated = m05.interpolate_uptake_at_pressure(iso.get('isotherm_data', []), TARGET_PRESSURE_BAR, units)
        if uptake is None:
            continue
        temp = iso.get('temperature')
        better = best_uptake is None or (extrapolated, abs((best_temp or 1000000000.0) - 298)) < (best_extrapolated, abs(temp - 298) if temp is not None else 1000000000.0)
        if better:
            best_uptake, best_temp, best_extrapolated, best_fname = (uptake, temp, extrapolated, fname)
    if best_fname is None:
        print(f'WARNING: no best isotherm resolved for {name!r}')
        continue
    iso = json.load(open(DATA_DIR / 'isodb_raw' / 'isotherms' / f'{best_fname}.json'))
    results.append({'material_name': name, 'primary_isotherm_filename': best_fname, 'primary_doi': iso.get('DOI', ''), 'primary_doi_year_hint': None})
out = pd.DataFrame(results)
out_path = DATA_DIR / 'real_co2_dataset_primary_doi.csv'
out.to_csv(out_path, index=False)
print(f'Resolved primary DOI for {len(out)} / {len(final_names)} materials')
print(f"Distinct primary DOIs: {out['primary_doi'].nunique()}")
missing = final_names - set(out['material_name'])
if missing:
    print('Materials with NO resolved primary DOI:', missing)
