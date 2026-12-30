import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Composition
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
CO2_KEY = 'CURLTUGMZLYLDI-UHFFFAOYSA-N'
TARGET_PRESSURE_BAR = 0.15
BARE_FORMULA = re.compile('^[\\[\\(]?[A-Z][a-z]?\\d*([\\[\\(\\)\\]\\.\\d A-Za-z,+\\-\\xb7]*)$')
ELEMENT_TOKEN = re.compile('[A-Z][a-z]?\\d*')

def looks_like_bare_formula(name):
    n = name.strip()
    if not n:
        return False
    if re.search('[A-Za-z]-\\d', n) or re.search('\\b(MOF|ZIF|MIL|UiO|HKUST|COF|NU|PCN|CPO|CAU|DUT|JUC|NOTT|UTSA|PAF|CTF)-', n, re.IGNORECASE):
        return False
    tokens = ELEMENT_TOKEN.findall(n)
    letters_covered = sum((len(t) for t in tokens))
    non_space_len = len(re.sub('\\s', '', n))
    if letters_covered < 0.6 * non_space_len or len(tokens) < 2:
        return False
    return True
CONFIRMED_NON_FRAMEWORK_CODENAMES = {'AC', 'AC1', 'AC2', 'AC3', 'AC WV1050', 'TiO2', 'GO', 'MWCNT', 'PEI MW600', 'PEI MW1800', 'PEI MW10000', 'MAXSORB', 'BPL', 'WV1050', 'CMS KP 407', 'Al13Fe4', 'Al13Fe4(P)', 'PS', 'Cu(I)Y', 'Cu(I)AC', 'ZEO13X', 'Zeo4A', 'NaY', 'NaUSY', 'CHA', 'LTA', 'M41S AM1', 'M41S AM2', 'M41S AM3', 'M41C14', 'MSG', 'MSG10', 'MSG20', 'MSG40', 'MSG60', 'ZMmt', 'DATPIM', 'UFC', 'MCN', 'PAF', 'SiFe', 'QOTHOY', 'XUBGUY', 'RIWMUH', 'CUGDIT', 'TRIPTA', 'TbL', 'PIA', 'PIB', 'PIC', 'PID', 'PR', 'NS1', 'NS2', 'NS3', 'SCWNH', 'ZrFA', 'ACZC', 'IH2', 'IH3', 'SZX', 'DUMMOP', 'PHA', 'CTPP', 'XFF', 'RFC', 'PFC', 'Ag@COF', 'TBICOF', 'CoMOF', 'PMO', '[La(TATAB)(H2O)].6H2O', '[Me2NH2][In(BPTC)]', '[Cd3Na6(BTC)4(H2O)12]H2O(CEH)'}
NAME_ALIASES = {'CuBTC': 'Cu3(C9H3O6)2'}

def try_parse_composition(name):
    try:
        comp = Composition(name)
        if len(comp) < 2 or comp.num_atoms < 2:
            return None
        return comp
    except Exception:
        return None
EXTRAPOLATION_TOLERANCE_BAR = 0.05
CO2_MOLAR_MASS_G_PER_MOL = 44.01
MOLAR_VOLUME_STP_CM3_PER_MOL = 22414.0

def _to_mmol_per_g(value, units):
    if units == 'mmol/g':
        return value
    if units in ('cm3(STP)/g', 'ml/g'):
        return value / MOLAR_VOLUME_STP_CM3_PER_MOL * 1000.0
    if units == 'mg/g':
        return value / CO2_MOLAR_MASS_G_PER_MOL
    return None

def interpolate_uptake_at_pressure(isotherm_data, target_p, units):
    pts = []
    for row in isotherm_data:
        p = row.get('pressure')
        a = row.get('total_adsorption')
        if p is None or a is None:
            continue
        a_mmol_g = _to_mmol_per_g(float(a), units)
        if a_mmol_g is None:
            return (None, False)
        pts.append((float(p), a_mmol_g))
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

def main():
    worklist = json.load(open(DATA_DIR / 'trade_name_curation_worklist.json'))
    verified_by_name = {r['name']: r['composition_formula'] for r in worklist if r['composition_status'] in ('VERIFIED', 'VERIFIED_CORRECTED') and r['composition_formula']}
    isos_meta = json.load(open(DATA_DIR / 'isodb_raw' / 'isotherms_metadata.json'))
    mats = json.load(open(DATA_DIR / 'isodb_raw' / 'materials_metadata.json'))
    name_by_hash = {m['hashkey']: m['name'] for m in mats}
    co2_meta = [x for x in isos_meta if x.get('category') == 'exp' and len(x.get('adsorbates', [])) == 1 and (x['adsorbates'][0].get('InChIKey') == CO2_KEY)]
    by_material = {}
    for meta in co2_meta:
        h = meta['adsorbent']['hashkey']
        by_material.setdefault(h, []).append(meta['filename'])
    rows = []
    n_formula_parsed = 0
    n_curated_verified = 0
    n_no_composition = 0
    n_no_pressure_bracket = 0
    for h, filenames in by_material.items():
        name = name_by_hash.get(h, '')
        comp = None
        comp_source = None
        if name in verified_by_name:
            comp = try_parse_composition(verified_by_name[name])
            if comp is not None:
                comp_source = 'curated_verified'
                n_curated_verified += 1
        if comp is None and name in NAME_ALIASES:
            comp = try_parse_composition(NAME_ALIASES[name])
            if comp is not None:
                comp_source = 'known_synonym_of_verified_material'
                n_curated_verified += 1
        if comp is None and name not in CONFIRMED_NON_FRAMEWORK_CODENAMES and looks_like_bare_formula(name):
            comp = try_parse_composition(name)
            if comp is not None:
                comp_source = 'bare_formula_name'
                n_formula_parsed += 1
        if comp is None:
            n_no_composition += 1
            continue
        best_uptake = None
        best_temp = None
        best_extrapolated = None
        n_isotherms_used = 0
        for fname in filenames:
            path = DATA_DIR / 'isodb_raw' / 'isotherms' / f'{fname}.json'
            if not path.exists():
                continue
            iso = json.load(open(path))
            units = iso.get('adsorptionUnits')
            uptake, extrapolated = interpolate_uptake_at_pressure(iso.get('isotherm_data', []), TARGET_PRESSURE_BAR, units)
            if uptake is None:
                continue
            n_isotherms_used += 1
            temp = iso.get('temperature')
            better = best_uptake is None or (extrapolated, abs((best_temp or 1000000000.0) - 298)) < (best_extrapolated, abs(temp - 298) if temp is not None else 1000000000.0)
            if better:
                best_uptake, best_temp, best_extrapolated = (uptake, temp, extrapolated)
        if best_uptake is None:
            n_no_pressure_bracket += 1
            continue
        rows.append({'material_name': name, 'hashkey': h, 'composition_reduced_formula': comp.reduced_formula, 'composition_formula': comp.formula, 'n_elements': len(comp.elements), 'co2_uptake_0p15bar_mmol_g': best_uptake, 'co2_uptake_0p15bar_temperature_K': best_temp, 'co2_uptake_extrapolated': best_extrapolated, 'n_isotherms_available': len(filenames), 'n_isotherms_bracketing_1bar': n_isotherms_used, 'composition_source': comp_source, 'source_doi': ','.join(sorted(set((json.load(open(DATA_DIR / 'isodb_raw' / 'isotherms' / f'{fn}.json')).get('DOI', '') for fn in filenames))))})
    df = pd.DataFrame(rows)
    out_path = DATA_DIR / 'real_co2_dataset.csv'
    df.to_csv(out_path, index=False)
    print(f'Real materials with a usable composition AND a CO2 uptake value bracketing {TARGET_PRESSURE_BAR} bar: {len(df)}')
    print(f'  via curated/verified trade-name formula: {n_curated_verified}')
    print(f'  via bare-formula-string name (mechanical parse): {n_formula_parsed}')
    print(f'Materials skipped, no usable composition at all: {n_no_composition}')
    print(f"Materials skipped, composition OK but no isotherm bracketed {TARGET_PRESSURE_BAR} bar (pressure range didn't cover it): {n_no_pressure_bracket}")
    print(f'Saved: {out_path}')
if __name__ == '__main__':
    main()
