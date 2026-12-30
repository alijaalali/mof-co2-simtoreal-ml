import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Structure
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
CO2_KEY = 'CURLTUGMZLYLDI-UHFFFAOYSA-N'
TARGET_PRESSURE_BAR = 0.15
EXTRAPOLATION_TOLERANCE_BAR = 0.05
UNIT_TO_MMOL_PER_G = {'mol/kg': 1.0, 'mmol/g': 1.0}

def interpolate_uptake_at_pressure(isotherm_data, target_p, units):
    factor = UNIT_TO_MMOL_PER_G.get(units)
    if factor is None:
        return (None, False)
    pts = []
    for row in isotherm_data:
        p = row.get('pressure')
        a = row.get('total_adsorption')
        if p is None or a is None:
            continue
        pts.append((float(p), float(a) * factor))
    if len(pts) < 2:
        return (None, False)
    pts.sort()
    pressures = [p for p, a in pts]
    adsorptions = [a for p, a in pts]
    if pressures[0] <= target_p <= pressures[-1]:
        return (float(np.interp(target_p, pressures, adsorptions)), False)
    if target_p < pressures[0] and pressures[0] - target_p <= EXTRAPOLATION_TOLERANCE_BAR:
        return (adsorptions[0], True)
    if target_p > pressures[-1] and target_p - pressures[-1] <= EXTRAPOLATION_TOLERANCE_BAR:
        return (adsorptions[-1], True)
    return (None, False)

def best_co2_isotherm_uptake(isotherms):
    best_uptake, best_temp, best_extrap = (None, None, None)
    for iso in isotherms:
        ads = iso.get('adsorbates', [])
        if len(ads) != 1 or ads[0].get('InChIKey') != CO2_KEY:
            continue
        uptake, extrap = interpolate_uptake_at_pressure(iso.get('isotherm_data', []), TARGET_PRESSURE_BAR, iso.get('adsorptionUnits'))
        if uptake is None:
            continue
        temp = iso.get('temperature')
        better = best_uptake is None or (extrap, abs((best_temp or 1000000000.0) - 298)) < (best_extrap, abs(temp - 298) if temp is not None else 1000000000.0)
        if better:
            best_uptake, best_temp, best_extrap = (uptake, temp, extrap)
    return (best_uptake, best_temp, best_extrap)

def main():
    pages = sorted(glob.glob(str(DATA_DIR / 'mofxdb_raw' / 'hMOF' / 'page_*.json')))
    rows = []
    n_total = 0
    n_with_co2_isotherm = 0
    n_bracketed = 0
    n_cif_fail = 0
    for page_path in pages:
        page = json.load(open(page_path))
        for r in page['results']:
            n_total += 1
            isotherms = r.get('isotherms', [])
            has_co2 = any((len(iso.get('adsorbates', [])) == 1 and iso['adsorbates'][0].get('InChIKey') == CO2_KEY for iso in isotherms))
            if not has_co2:
                continue
            n_with_co2_isotherm += 1
            uptake, temp, extrapolated = best_co2_isotherm_uptake(isotherms)
            if uptake is None:
                continue
            n_bracketed += 1
            try:
                s = Structure.from_str(r['cif'], fmt='cif')
                comp = s.composition
            except Exception:
                n_cif_fail += 1
                continue
            rows.append({'material_name': r.get('name'), 'mofxdb_id': r.get('id'), 'composition_reduced_formula': comp.reduced_formula, 'composition_formula': comp.formula, 'n_elements': len(comp.elements), 'co2_uptake_0p15bar_mmol_g': uptake, 'co2_uptake_0p15bar_temperature_K': temp, 'co2_uptake_extrapolated': extrapolated, 'lcd': r.get('lcd'), 'pld': r.get('pld'), 'void_fraction': r.get('void_fraction'), 'surface_area_m2g': r.get('surface_area_m2g'), 'surface_area_m2cm3': r.get('surface_area_m2cm3')})
    df = pd.DataFrame(rows)
    out_path = DATA_DIR / 'simulated_hmof_co2_dataset.csv'
    df.to_csv(out_path, index=False)
    print(f'hMOF total structures scanned: {n_total}')
    print(f'  with a CO2 isotherm record (any pressure range): {n_with_co2_isotherm}')
    print(f'  with a CO2 isotherm bracketing {TARGET_PRESSURE_BAR} bar: {n_bracketed}')
    print(f'  CIF parse failures (dropped): {n_cif_fail}')
    print(f'Final usable simulated-training rows: {len(df)}')
    print(f'Saved: {out_path}')
if __name__ == '__main__':
    main()
