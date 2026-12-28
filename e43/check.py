import json,os,csv
from pathlib import Path
from transformers import AutoTokenizer
base=Path(__file__).resolve().parents[1]
cells=json.loads((base/'e42/kaggle/E42.ipynb').read_text())['cells']
exec(''.join(cells[3]['source']))
exec((base/'e43/labels.py').read_text())
tok=AutoTokenizer.from_pretrained(os.environ['E4_MODEL'],local_files_only=True)
S,C,W=4,64,256
prior=json.loads((base/'results/e41/custom.json').read_text())
rows=[]
names=set()
for split in ['original','fresh']:
 for i in range(50):
    rec=sample(split,i)
    q=rec['qs'][0]
    projects=set(re.findall(r'Project ([A-Za-z ]+)\.',rec['history']))
    assert len(projects)==8 and names.isdisjoint(projects)
    names.update(projects)
    offsets=tok(rec['history'],add_special_tokens=False,return_offsets_mapping=True).offset_mapping
    n=len(offsets)
    count=(n-S-W)//C
    off=count-max(0,(max(2048,n//10)-2*count-(n-count*C)-8*C)//C)
    m2=None
    if split=='original':
        assert prior[i]['off']==off and prior[i]['n']==n
        m2=prior[i]['ranks']['M2_cal']['top']
    index=index_history(rec['history'],offsets,off)
    groups=automatic(index,q['question'],off,m2)
    assert not candidates(index,'Which color for Fictional Example Island?',True)
    ev=evidence_for(offsets,rec['span'],off)
    for method,group in groups.items():
        rows.append(dict(split=split,id=q['id'],method=method,index_bytes=len(index) if method!='M2' else 0,
            evidence=ev,chunks=group,covered=int(set(ev)<=set(group))))
with (base/'results/e43/coverage.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(Counter((r['split'],r['method'],r['covered'],r['index_bytes']) for r in rows))
e42=json.loads((base/'results/e42/rows.json').read_text())
forced={r['id']:r for r in e42 if r['method']=='forced' and r['k']==4}
matched=[forced[r['id']] for r in rows if r['method']=='hybrid' and list(r['chunks'])==forced[r['id']]['chunks']]
print('Prior forced selections matched',len(matched),'prior correct values',sum(r['value32'] for r in matched))
