"""Recompute paired descriptive comparisons from saved synthetic predictions, CPU only."""
import csv
import numpy as np
from scipy.stats import binomtest
import json
from collections import Counter
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
results = root / 'results'
output = []
def read(path):
    return json.loads((results / path).read_text())

for stage, count in [('e42',400),('e43',700),('e44',700)]:
    folder = results / stage
    with zipfile.ZipFile(folder / (stage+'-results.zip')) as archive:
        assert archive.testzip() is None
        for name in ('rows.json','summary.csv','answers.csv','environment.json'):
            assert archive.read(name)==(folder/name).read_bytes()
    rows = read(stage+'/rows.json')
    assert len(rows)==count
    if stage=='e42':
        continue
    index = {(r['id'],r['method']):r for r in rows}
    assert len(index)==count
    for s in csv.DictReader((folder/'summary.csv').open()):
        group=[r for r in rows if r['split']==s['split'] and r['method']==s['method']]
        assert len(group)==int(s['n'])==50
        for key,column in [('exact32','exact_pct'),('value32','value_pct'),('covered','covered_pct')]:
            assert sum(r[key] for r in group)*2==float(s[column])
    for split in ('original','fresh','pooled'):
        ids=[r['id'] for r in rows if r['method']=='hybrid' and split in ('pooled',r['split'])]
        for other in ('full','M2','name_field','forced'):
            pairs=[(index[i,'hybrid'],index[i,other]) for i in ids]
            for a,b in pairs:
                assert (a['question'],a['gold'])==(b['question'],b['gold'])
                if other=='forced':
                    assert a['chunks']==b['chunks'] and a['tokens']==b['tokens']
            for metric in ('value32','exact32'):
                diff=Counter(a[metric]-b[metric] for a,b in pairs)
                # Resample paired questions with replacement, as in protocol section 6.
                x=np.array([a[metric]-b[metric] for a,b in pairs],dtype=float)
                draws=np.random.default_rng(0).choice(x,(10000,len(x)),replace=True)
                low,high=np.percentile(draws.mean(axis=1)*100,[2.5,97.5])
                n_discordant=diff[1]+diff[-1]
                p=binomtest(diff[1],n_discordant).pvalue if n_discordant else None
                output.append(dict(stage=stage,split=split,metric=metric,reference=other,n=len(ids),
                    hybrid=sum(a[metric] for a,b in pairs),reference_correct=sum(b[metric] for a,b in pairs),
                    wins=diff[1],losses=diff[-1],ties=diff[0],low95_pp=round(low,2),high95_pp=round(high,2),mcnemar_p=p,delta_pp=100*(diff[1]-diff[-1])/len(ids)))
    for m in ['hybrid','name_field']:
        g=[r for r in rows if r['method']==m]
        print(stage,m,'chunk zero',sum(0 in r['chunks'] for r in g),'of',len(g))
with (results/'paired_comparisons.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(output[0]))
    w.writeheader()
    w.writerows(output)
print('Verified E4.2–4.4 archive integrity and wrote',len(output),'paired comparisons.')
