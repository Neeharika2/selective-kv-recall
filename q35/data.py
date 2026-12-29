"""Development data only: 50 synthetic histories and 100 LoCoMo questions, with evidence character spans."""
import json, re, sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from e4.data import custom, locomo_source

def locomo(path=base/'data/locomo10.json'):
    raw={s['sample_id']:s for s in json.loads(Path(path).read_text())}
    out=[]
    for c in locomo_source(path)[2:]:   # first two calibrate, last five are the untouched test set
        conv,h=raw[c['id']]['conversation'],c['history']
        at=h.index('<|im_start|>user\n')+len('<|im_start|>user\n')
        spans,dates,i={},[],1
        while f'session_{i}' in conv:
            size=len(conv[f'session_{i}_date_time'])+1
            dates.append([at,at+size]); at+=size
            for t in conv[f'session_{i}']:
                line=t['speaker']+': '+t['text']+'\n'
                assert h[at:at+len(line)]==line
                spans[t['dia_id']]=[at,at+len(line)]; at+=len(line)
            i+=1
        assert at==len(h)
        for q in c['qs']:
            source=raw[c['id']]['qa'][int(q['id'].rsplit('-',1)[1])]
            assert source['question']==q['question']
            ids=re.findall(r'D\d+:\d+',' '.join(source.get('evidence',[])))
            q['spans']=[spans[d] for d in dict.fromkeys(ids) if d in spans]
        out.append(dict(id=c['id'],task='locomo',history=h,dates=dates,qs=c['qs']))
    return out

def synthetic(n=50):
    out=[]
    for i in range(n):
        r=custom(0,i); q=r['qs'][0]
        out.append(dict(id=r['id'],task='synthetic',history=r['history'],qs=[dict(q,spans=[r['span']])]))
    return out
