import json
import re
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
CO2_KEY = 'CURLTUGMZLYLDI-UHFFFAOYSA-N'
MOF_PATTERN = re.compile('(MOF|ZIF|UiO|HKUST|MIL-|CPO-|PCN-|IRMOF|NU-\\d|CAU-|DUT-|SIFSIX|MAF-|JUC-|NOTT-|BUT-|ZJU-|FJI-|SNU-|USTC-|UTSA-|FMOF|bio-?MOF|DMOF|Basolite|ftw-MOF|rht-MOF|TOB-|LIFM-|NTU-|HIAM-|PMOF)', re.IGNORECASE)
COF_PATTERN = re.compile('COF|PAF-|CTF-', re.IGNORECASE)

def base_name(name):
    return name.strip()

def main():
    isos = json.load(open(DATA_DIR / 'isodb_raw' / 'isotherms_metadata.json'))
    mats = json.load(open(DATA_DIR / 'isodb_raw' / 'materials_metadata.json'))
    name_by_hash = {m['hashkey']: m['name'] for m in mats}
    co2 = [x for x in isos if x.get('category') == 'exp' and len(x.get('adsorbates', [])) == 1 and (x['adsorbates'][0].get('InChIKey') == CO2_KEY)]
    by_hash = {}
    for x in co2:
        h = x['adsorbent']['hashkey']
        rec = by_hash.setdefault(h, {'name': name_by_hash.get(h, ''), 'dois': set(), 'n_isotherms': 0, 'filenames': []})
        rec['dois'].add(x.get('DOI', ''))
        rec['n_isotherms'] += 1
        rec['filenames'].append(x['filename'])
    worklist = []
    for h, rec in by_hash.items():
        name = rec['name']
        is_mof = bool(MOF_PATTERN.search(name))
        is_cof = bool(COF_PATTERN.search(name))
        if not (is_mof or is_cof):
            continue
        worklist.append({'hashkey': h, 'name': name, 'category_guess': 'COF' if is_cof and (not is_mof) else 'MOF', 'n_isotherms': rec['n_isotherms'], 'dois': sorted((d for d in rec['dois'] if d)), 'filenames': rec['filenames'], 'composition_formula': None, 'composition_source': None, 'composition_status': 'NOT_YET_VERIFIED'})
    worklist.sort(key=lambda r: -r['n_isotherms'])
    out_path = DATA_DIR / 'trade_name_curation_worklist.json'
    with open(out_path, 'w') as f:
        json.dump(worklist, f, indent=2)
    print(f"Worklist: {len(worklist)} trade-named materials ({sum((1 for r in worklist if r['category_guess'] == 'MOF'))} MOF, {sum((1 for r in worklist if r['category_guess'] == 'COF'))} COF)")
    print(f"Total isotherms covered: {sum((r['n_isotherms'] for r in worklist))}")
    print(f'Saved to {out_path}')
if __name__ == '__main__':
    main()
