"""The 100 questions of Tests 1-4 (3 chats) and 260 new ones from two development chats that were not used to choose the search."""
import importlib.util,json,random,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def items():
    out=[dict(c,part='earlier') for c in load('q',root/'q35/data.py').locomo()]
    raw={x['sample_id']:x for x in json.loads((root/'data/locomo10.json').read_text())}
    for c in load('d5',root/'test5/data.py').chats():
        if c['id'] not in ('conv-48','conv-49'): continue
        conv,h=raw[c['id']]['conversation'],c['history']; at=h.index('<|im_start|>user\n')+17; spans,dates,i={},[],1
        while f'session_{i}' in conv:
            size=len(conv[f'session_{i}_date_time'])+1; dates.append([at,at+size]); at+=size
            for t in conv[f'session_{i}']:
                line=t['speaker']+': '+t['text']+'\n'; assert h[at:at+len(line)]==line; spans[t['dia_id']]=[at,at+len(line)]; at+=len(line)
            i+=1
        cut=int(.97*len(h)); known,trick=[],[]              # evidence must be in the part that is removed
        for q in c['qs']:
            r=raw[c['id']]['qa'][int(q['id'].rsplit('-',1)[1])]
            if q['last']>cut: continue
            q=dict(id=q['id'],category=q['category'],question=q['question'],gold='unknown' if q['category']==5 else str(r['answer']),
                spans=[spans[x] for x in dict.fromkeys(re.findall(r'D\d+:\d+',' '.join(r['evidence'])))])
            (trick if q['category']==5 else known).append(q)
        rng=random.Random(7); out.append(dict(id=c['id'],task='locomo',part='new',history=h,dates=dates,qs=rng.sample(known,100)+rng.sample(trick,30)))
    return out
