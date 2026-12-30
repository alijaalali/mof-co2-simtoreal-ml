import json
import time
import urllib.request
from pathlib import Path
BASE = 'https://adsorption.nist.gov/isodb/api'
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
RAW_DIR = DATA_DIR / 'isodb_raw' / 'isotherms'
RAW_DIR.mkdir(parents=True, exist_ok=True)
CO2_KEY = 'CURLTUGMZLYLDI-UHFFFAOYSA-N'

def fetch_json(url, retries=3, timeout=30):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-script/1.0'})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as exc:
            if attempt == retries - 1:
                print(f'FAILED {url}: {exc}')
                return None
            time.sleep(2.0 * (attempt + 1))

def main():
    with open(DATA_DIR / 'isodb_raw' / 'isotherms_metadata.json') as f:
        all_isotherms = json.load(f)
    co2_single = [x for x in all_isotherms if x.get('category') == 'exp' and len(x.get('adsorbates', [])) == 1 and (x['adsorbates'][0].get('InChIKey') == CO2_KEY)]
    print(f'Target isotherms: {len(co2_single)}')
    done = 0
    failed = []
    for i, meta in enumerate(co2_single):
        fname = meta['filename']
        out_path = RAW_DIR / f'{fname}.json'
        if out_path.exists():
            done += 1
            continue
        url = f'{BASE}/isotherm/{fname}.json'
        data = fetch_json(url)
        if data is None:
            failed.append(fname)
            continue
        with open(out_path, 'w') as f:
            json.dump(data, f)
        done += 1
        if (i + 1) % 100 == 0:
            print(f'{i + 1}/{len(co2_single)} processed, {done} saved, {len(failed)} failed')
        time.sleep(0.15)
    print(f'DONE. {done} saved, {len(failed)} failed.')
    if failed:
        with open(DATA_DIR / 'isodb_raw' / 'failed_isotherms.json', 'w') as f:
            json.dump(failed, f, indent=2)
if __name__ == '__main__':
    main()
