import json
import sys
import time
import urllib.request
from pathlib import Path
BASE = 'https://mof.tech.northwestern.edu/mofs.json'
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
OUT_DIR = DATA_DIR / 'mofxdb_raw'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CO2_KEY = 'CURLTUGMZLYLDI-UHFFFAOYSA-N'
PAGE_SIZE = 200

def fetch_json(url, retries=4, timeout=60):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-script/1.0'})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as exc:
            if attempt == retries - 1:
                print(f'FAILED {url}: {exc}', flush=True)
                return None
            time.sleep(3.0 * (attempt + 1))

def slim_record(rec):
    co2_heats = []
    for h in rec.get('heats', []):
        ads_keys = [a.get('InChIKey') for a in h.get('adsorbates', [])]
        if ads_keys == [CO2_KEY]:
            co2_heats.append(h)
    out = dict(rec)
    out['co2_heats'] = co2_heats
    return out

def pull_database(db_name):
    out_dir = OUT_DIR / db_name
    out_dir.mkdir(parents=True, exist_ok=True)
    page = 1
    total_pages = None
    n_structs = 0
    n_with_co2 = 0
    while True:
        out_path = out_dir / f'page_{page:04d}.json'
        if out_path.exists():
            with open(out_path) as f:
                cached = json.load(f)
            total_pages = cached.get('pages', total_pages)
            results = cached.get('results', [])
        else:
            url = f'{BASE}?database={db_name}&limit={PAGE_SIZE}&page={page}'
            data = fetch_json(url)
            if data is None:
                print(f'{db_name}: giving up on page {page} after retries', flush=True)
                break
            total_pages = data.get('pages')
            results = data.get('results', [])
            slimmed = [slim_record(r) for r in results]
            with open(out_path, 'w') as f:
                json.dump({'page': page, 'pages': total_pages, 'results': slimmed}, f)
            results = slimmed
        n_structs += len(results)
        n_with_co2 += sum((1 for r in results if r.get('co2_heats')))
        print(f"{db_name} page {page}/{total_pages}: {len(results)} structures ({sum((1 for r in results if r.get('co2_heats')))} with CO2 data) [cumulative: {n_structs} structs, {n_with_co2} with CO2]", flush=True)
        if total_pages is None or page >= total_pages:
            break
        page += 1
        time.sleep(0.5)
    print(f'=== {db_name} DONE: {n_structs} structures, {n_with_co2} with CO2 isotherm data ===', flush=True)
    return (n_structs, n_with_co2)

def main():
    databases = sys.argv[1:] if len(sys.argv) > 1 else ['hMOF', 'Tobacco']
    summary = {}
    for db in databases:
        n_structs, n_with_co2 = pull_database(db)
        summary[db] = {'n_structures': n_structs, 'n_with_co2': n_with_co2}
    with open(DATA_DIR / 'mofxdb_pull_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print('FULL SUMMARY:', json.dumps(summary, indent=2), flush=True)
if __name__ == '__main__':
    main()
