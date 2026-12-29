"""Development questions from E4, joined to LoCoMo's annotated evidence turns."""
import json, re, sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from e4.data import locomo_source

def load(path=base/'data/locomo10.json'):
    raw={s['sample_id']:s for s in json.loads(Path(path).read_text())}
    out=[]
    for c in locomo_source(path)[2:]:   # first two are calibration, last five stay untouched
        conv=raw[c['id']]['conversation']
        turns={}
        for s in range(1,100):
            for i,t in enumerate(conv.get(f'session_{s}',[])):
                turns[t['dia_id']]=(s,i,t['speaker']+': '+t['text']+'\n')
        end=c['history'].index('<|im_start|>user\n')+len('<|im_start|>user\n')
        for q in c['qs']:
            source=raw[c['id']]['qa'][int(q['id'].rsplit('-',1)[1])]
            assert source['question']==q['question']
            ids=re.findall(r'D\d+:\d+',' '.join(source.get('evidence',[])))
            text,last='',None
            for s,i,line in sorted({turns[d] for d in ids if d in turns}):
                if s!=last: text+=conv[f'session_{s}_date_time']+'\n'
                text+=line; last=s
            q['evidence']=text
        out.append(dict(id=c['id'],header=c['history'][:end],history=c['history'],qs=c['qs']))
    assert sum(len(c['qs']) for c in out)==100
    return out
