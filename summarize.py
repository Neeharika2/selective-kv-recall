"""Summarize a completed Kaggle smoke test."""
import json
from pathlib import Path
from statistics import mean

data = json.loads((Path(__file__).parent / 'results' / 'pilot.json').read_text())
rows = data['rows']
assert len(rows) == 10 and len({r['name'] for r in rows}) == 10
for r in rows:
    assert len(set(r['top'])) == 4 and all(0 <= i < data['offloaded'] for i in r['top'])
    assert 0 <= r['mass4'] <= 1 and 0 < r['missing'] <= 1
print(data['model'], data['n'], 'history tokens,', data['offloaded'], 'offloaded chunks')
for tag in ['full', 'never', 'random', 'recent', 'oracle', 'evidence']:
    print(tag, sum(r['predictions'][tag] == r['gold'] for r in rows), '/', len(rows))
print('Evidence start chunk in top 4', sum(r['evidence'] in r['top'] for r in rows), '/', len(rows))
print('Mean oracle mass recall', format(mean(r['mass4'] for r in rows), '.2%'))
