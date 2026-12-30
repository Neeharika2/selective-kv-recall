"""Five development chats and every usable LoCoMo question with evidence spans. The last five chats stay untouched."""
import json,re,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(base))
from e4.data import locomo_source

def chats(path=base/'data/locomo10.json'):
    raw={s['sample_id']:s for s in json.loads(Path(path).read_text())}; out=[]
    for c in locomo_source(path):
        conv,h=raw[c['id']]['conversation'],c['history']
        at=h.index('<|im_start|>user\n')+len('<|im_start|>user\n'); spans,ends,i={},[],1
        while f'session_{i}' in conv:
            at+=len(conv[f'session_{i}_date_time'])+1
            for t in conv[f'session_{i}']:
                line=t['speaker']+': '+t['text']+'\n'; assert h[at:at+len(line)]==line
                spans[t['dia_id']]=[at,at+len(line)]; at+=len(line); ends.append(at)
            i+=1
        assert at==len(h); qs=[]
        for k,r in enumerate(raw[c['id']]['qa']):
            ids=list(dict.fromkeys(re.findall(r'D\d+:\d+',' '.join(r.get('evidence',[])))))
            if r['category']==3 or not ids or any(d not in spans for d in ids): continue   # open-ended or unclear evidence
            qs.append(dict(id=f"{c['id']}-{k}",category=int(r['category']),question=r['question'],
                first=min(spans[d][0] for d in ids),last=max(spans[d][1] for d in ids)))
        out.append(dict(id=c['id'],history=h,ends=ends,qs=qs))
    assert len(out)==5
    return out
