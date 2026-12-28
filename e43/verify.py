"""Verify E4.3 saved answers and compare paired results against earlier runs."""
import json,csv,re,zipfile,os
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parents[1]
p=base/'results/e43'
with zipfile.ZipFile(p/'e43-results.zip') as z:
    assert z.testzip() is None
    for name in ['environment.json','rows.json','summary.csv','answers.csv']:
        assert z.read(name)==(p/name).read_bytes()
rows=json.loads((p/'rows.json').read_text())
prior={(r['id'],r['method']):r for r in json.loads((base/'results/e42/rows.json').read_text()) if r['k'] in (0,4)}
idx={(r['id'],r['method']):r for r in rows}
assert len(idx)==len(rows)==700
book=json.loads((base/'e43/kaggle/E43.ipynb').read_text())
for i in (3,4,6):exec(''.join(book['cells'][i]['source']))
from statistics import mean
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(os.environ['E4_MODEL'],local_files_only=True)
S,C=4,64
for split in ['original','fresh']:
    for i in range(50):
        rec=sample(split,i)
        q=rec['qs'][0]
        uid=q['id']
        ref=idx[uid,'M2']
        offsets=tok(rec['history'],add_special_tokens=False,return_offsets_mapping=True).offset_mapping
        assert len(offsets)==ref['n']
        index=index_history(rec['history'],offsets,ref['off'])
        choices=automatic(index,q['question'],ref['off'],ref['chunks'])
        assert len(index)==idx[uid,'name_field']['index_bytes']
        ev=evidence_for(offsets,rec['span'],ref['off'])
        # M2 is stored in chronological order, so only verify its set and the hybrid's membership.
        for m in ['name','name_field','M2','hybrid','forced','never','full']:
            r=idx[uid,m]
            assert r['gold']==q['gold'] and r['question']==q['question'] and r['split']==split
            assert r['evidence']==ev and r['covered']==(set(ev)<=set(r['chunks']))
            assert r['same_as_forced']==(r['chunks']==idx[uid,'forced']['chunks'])
            if m in ('name','name_field'):assert list(choices[m])==r['chunks']
            if m=='hybrid':
                assert set(r['chunks'])<=set(ref['chunks']+ev) and r['same_as_forced']
                assert r['raw']==idx[uid,'forced']['raw']
            if m not in ('full','never'):assert len(set(r['chunks']))==4
            assert tok.decode(r['tokens'])==r['raw']
            assert r['answer32']==r['raw'].strip().lower().rstrip('.')
            assert r['value32']==(single_value(r['answer32'],q['category'])==q['gold'])
            assert r['exact32']==(r['answer32']==q['gold'])
            if split=='original' and m in ('full','never','M2','forced','hybrid'):
                old=prior[uid,'forced' if m=='hybrid' else m]
                assert old['chunks']==r['chunks'] and old['answer32']==r['answer32']
assert list(csv.DictReader((p/'summary.csv').open()))==[{k:'' if v is None else str(v) for k,v in a.items()} for a in summarize(rows)]
for split in ['original','fresh']:
    hybrid=[r for r in rows if r['split']==split and r['method']=='hybrid']
    for m in ['full','name_field','M2']:
        print(split,m,Counter(r['value32']-idx[r['id'],m]['value32'] for r in hybrid))
    print(Counter((r['question'].split()[0],r['value32']) for r in hybrid))
    print(Counter((r['category'],r['question'].split()[0],r['value32']) for r in hybrid))
