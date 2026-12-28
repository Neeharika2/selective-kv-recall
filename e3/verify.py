"""Run after the CPU comparison to verify against independent saved pilots."""
from pathlib import Path
import json
from collections import Counter
from statistics import mean

root=Path(__file__).resolve().parents[1]/'results'
def rows(file):
    return json.loads((root/file).read_text())['rows']

pilot=rows('e3/pilot.json')
for a,b,c in zip(pilot,rows('recall.oracle.json'),rows('pilot.json'),strict=True):
    methods=a['methods']
    assert a['question']==b['question'] and a['gold']==b['gold']==c['gold']
    assert a['evidence'][0]==c['evidence']
    assert abs(a['true_mu']-b['true_mu'])<1e-5
    assert abs(methods['M2']['mu']-b['mu'])<1e-5
    assert methods['M2']['top']==b['top'] and methods['M2']['answer']==b['always']
    assert methods['oracle']['top']==c['top']
    assert all(methods[k]['answer']==c['predictions'][k] for k in ('random','oracle','recent','full','never'))
print('Matched prior CPU pilot and label outputs for all 10 prompts.')
mixed=rows('e3/mixed.json')
assert Counter(r['kind'] for r in mixed)=={'old':40,'both':20,'resident':30,'independent':10}
for rows_ in [pilot,mixed]:
    for row in rows_:
        assert bool(row['evidence'])==(row['kind'] in ('old','both'))
        assert len(row['methods'])==11
        seen={}
        for method,entry in row['methods'].items():
            ids=tuple(sorted(entry['top']))
            assert seen.setdefault(ids,entry['answer'])==entry['answer']
            if method in ['never','full']: continue
            assert len(ids)==4 and len(set(ids))==4
            assert entry['mass']<=row['methods']['oracle']['mass']+1e-6
            if row['evidence']:
                assert entry['hit']==(row['evidence'][0] in ids)
                assert entry['all_chunks']==set(row['evidence']).issubset(ids)
    print(len(rows_),'questions checked across 11 conditions.')
for tag in ('M1','M3','M4','M5','M6','oracle'):
    for kind in ['old','both','all']:
        group=[r for r in mixed if kind=='all' or r['kind']==kind]
        pairs=Counter((r['methods']['M2']['answer']==r['gold'],r['methods'][tag]['answer']==r['gold']) for r in group)
        print(tag,kind,'gains',pairs[False,True],'losses',pairs[True,False])
import re
both=[r for r in mixed if r['kind']=='both']
print('Two-colour diagnostic, exact ordered words ignoring punctuation, out of 20')
for tag in both[0]['methods']:
    print(tag,sum(re.findall(r'\w+',r['methods'][tag]['answer'])==r['gold'].split() for r in both))
