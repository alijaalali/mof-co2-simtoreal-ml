import json
import re
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
CO2_KEY = 'CURLTUGMZLYLDI-UHFFFAOYSA-N'
MOF_PATTERN = re.compile('(MOF|ZIF|UiO|HKUST|MIL-|CPO-|PCN-|IRMOF|NU-\\d|CAU-|DUT-|SIFSIX|MAF-|JUC-|NOTT-|BUT-|ZJU-|FJI-|SNU-|USTC-|UTSA-|FMOF|bio-?MOF|DMOF|Basolite|ftw-MOF|rht-MOF|TOB-|LIFM-|NTU-|HIAM-|PMOF)', re.IGNORECASE)
COF_PATTERN = re.compile('COF|PAF-|CTF-', re.IGNORECASE)
FORMULA_LIKE = re.compile('^[\\[\\(]?[A-Z][a-z]?\\d*([\\[\\(\\)\\]\\.\\d A-Za-z,+\\-·]*)$')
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
    if letters_covered < 0.6 * non_space_len:
        return False
    if len(tokens) < 2:
        return False
    return True

def main():
    isos = json.load(open(DATA_DIR / 'isodb_raw' / 'isotherms_metadata.json'))
    mats = json.load(open(DATA_DIR / 'isodb_raw' / 'materials_metadata.json'))
    name_by_hash = {m['hashkey']: m['name'] for m in mats}
    co2 = [x for x in isos if x.get('category') == 'exp' and len(x.get('adsorbates', [])) == 1 and (x['adsorbates'][0].get('InChIKey') == CO2_KEY)]
    hashes = sorted(set((x['adsorbent']['hashkey'] for x in co2)))
    n_isos_by_hash = {}
    for x in co2:
        h = x['adsorbent']['hashkey']
        n_isos_by_hash[h] = n_isos_by_hash.get(h, 0) + 1
    records = []
    for h in hashes:
        name = name_by_hash.get(h, '')
        is_mof_named = bool(MOF_PATTERN.search(name))
        is_cof_named = bool(COF_PATTERN.search(name))
        is_formula = looks_like_bare_formula(name)
        records.append({'hashkey': h, 'name': name, 'n_isotherms': n_isos_by_hash[h], 'mof_trade_name_pattern': is_mof_named, 'cof_trade_name_pattern': is_cof_named, 'bare_formula_pattern': is_formula})
    out_path = DATA_DIR / 'isodb_real_co2_materials_classified.json'
    with open(out_path, 'w') as f:
        json.dump(records, f, indent=2)
    n_mof = sum((r['mof_trade_name_pattern'] for r in records))
    n_cof = sum((r['cof_trade_name_pattern'] for r in records))
    n_formula = sum((r['bare_formula_pattern'] for r in records))
    n_neither = sum((not (r['mof_trade_name_pattern'] or r['cof_trade_name_pattern'] or r['bare_formula_pattern']) for r in records))
    print(f'Total unique real-exp single-component-CO2 materials: {len(records)}')
    print(f'  MOF trade-name pattern:   {n_mof}')
    print(f'  COF trade-name pattern:   {n_cof}')
    print(f'  Bare-formula-style name:  {n_formula}')
    print(f'  Neither (other adsorbents or unresolved naming): {n_neither}')
if __name__ == '__main__':
    main()
