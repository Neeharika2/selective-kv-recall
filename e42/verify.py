from pathlib import Path
import csv,json,re
from collections import Counter
base=Path(__file__).resolve().parents[1]
p=base/'results/e42'
rows=json.loads((p/'rows.json').read_text())
prior={r['id']:r for r in json.loads((base/'results/e41/custom.json').read_text())}
assert len(prior)==50 and len(rows)==400
idx={(r['id'],r['method'],r['k']):r for r in rows}
assert len(idx)==400
for r in rows:
    q=prior[r['id']]
    assert q['gold']==r['gold'] and r['question']==q['question']
    assert r['covered']==(set(r['evidence'])<=set(r['chunks']))
    assert r['covered']==(r['method'] in ('full','forced'))
    assert len(r['chunks'])==len(set(r['chunks']))==(r['k'] or (q['off'] if r['method']=='full' else 0))
    assert r['answer32']==r['raw'].strip().lower().rstrip('.')
    assert not r['limit32'] and not r['exact32'] and r['answer32']!=r['gold']
    assert bool(r['value32'])==bool(re.search(r'\b'+r['gold']+r'\b',r['answer32']))
    if r['value32']:
        assert r['answer32'].split('.')[0]==r['question'][8:-1].lower()+' is '+r['gold']
    if r['method'] in ('full','never','M2'):
        key='M2_cal'+str(r['k']) if r['k'] else r['method']
        assert r['answer32']==q['answers'][key]['answer32']
for i in prior:
    for k in (4,8):
        m,f,c=[set(idx[i,name,k]['chunks']) for name in ('M2','forced','control')]
        assert m-f==m-c and m==set(prior[i]['ranks']['M2_cal']['top'][:k])
        assert f-m==set(idx[i,'forced',k]['evidence'])-m
for s in csv.DictReader((p/'summary.csv').open()):
    group=[idx[i,s['method'],int(s['k'] or 0)] for i in prior]
    assert len(group)==int(s['n']) and sum(r['value32'] for r in group)*2==float(s['value_pct'])
    print(s['method'],s['k'],Counter((r['value32'],idx[r['id'],'full',0]['value32']) for r in group))
