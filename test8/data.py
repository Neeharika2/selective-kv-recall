"""Test 7's 360 questions, each chat's messages for EpiCache, and Test 7's answers that are reused."""
import importlib.util,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('d7',root/'test7/data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
def items():
    raw={x['sample_id']:x['conversation'] for x in json.loads((root/'data/locomo10.json').read_text())}; out=d.items()
    for it in out:
        conv,i,turns=raw[it['id']],1,[]
        while f'session_{i}' in conv: turns+=[[t['speaker'],t['text']] for t in conv[f'session_{i}']]; i+=1
        it['turns']=turns
    return out
def earlier():
    keep=('full','now4','new16_date','rag8_date'); out={}
    for r in json.loads((root/'runs/test7-manual/rows.json').read_text()):
        if r['condition'] in keep: out.setdefault(r['id'],{})[r['condition']]={k:r[k] for k in ('answer','score','ms','visible_kv_mib')}
    assert len(out)==360 and all(len(v)==4 for v in out.values())
    return out
