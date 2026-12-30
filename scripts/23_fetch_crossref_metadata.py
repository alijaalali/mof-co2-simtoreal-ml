import json
import time
import urllib.request
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
dois = [l.strip() for l in open('/tmp/primary_dois.txt') if l.strip()]
out = {}
for doi in dois:
    url = f'https://api.crossref.org/works/{doi}'
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'mailto:research@example.org'})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)['message']
            out[doi] = {'title': data.get('title', [''])[0] if data.get('title') else '', 'authors': [{'given': a.get('given', ''), 'family': a.get('family', '')} for a in data.get('author', [])], 'container_title': data.get('container-title', [''])[0] if data.get('container-title') else '', 'volume': data.get('volume', ''), 'page': data.get('page', ''), 'article_number': data.get('article-number', ''), 'year': (data.get('published-print') or data.get('published-online') or data.get('issued') or {}).get('date-parts', [[None]])[0][0], 'doi': doi}
            print(f"OK  {doi}  -> {out[doi]['container_title']}, {out[doi]['year']}")
            break
        except Exception as e:
            print(f'retry {attempt} {doi}: {e}')
            time.sleep(2)
    else:
        out[doi] = {'error': 'failed after 3 attempts'}
        print(f'FAIL {doi}')
    time.sleep(0.3)
json.dump(out, open(DATA_DIR / 'crossref_metadata_primary_sources.json', 'w'), indent=2)
print(f"\nSaved {len(out)} entries, {sum((1 for v in out.values() if 'error' not in v))} successful")
