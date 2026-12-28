"""Check archived E4.4 predictions against E4.3 and recompute paired metrics."""
import csv,json,os,zipfile,math
from pathlib import Path
from statistics import mean
from collections import Counter
from transformers import AutoTokenizer
base=Path(__file__).resolve().parents[1]
p=base/'results/e44'
with zipfile.ZipFile(p/'e44-results.zip') as z:
    assert z.testzip() is None
    for name in ['environment.json','answers.csv','rows.json','summary.csv']:
        assert z.read(name)==(p/name).read_bytes()
env=json.loads((p/'environment.json').read_text())
assert env['complete'] and not env['thinking'] and env['calibration_count']==25 and len(env['log_scales'])==36
assert all(len(x)==8 and all(map(math.isfinite,x)) for x in env['log_scales'])
rows=json.loads((p/'rows.json').read_text())
idx={(r['id'],r['method']):r for r in rows}
prior={(r['id'],r['method']):r for r in json.loads((base/'results/e43/rows.json').read_text())}
assert len(idx)==len(rows)==700 and idx.keys()==prior.keys()
book=json.loads((base/'e44/kaggle/E44.ipynb').read_text())
for i in [4,5,6]:exec(''.join(book['cells'][i]['source']))
tok=AutoTokenizer.from_pretrained(os.environ['QWEN3_TOKENIZER'],local_files_only=True)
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
        ev=evidence_for(offsets,rec['span'],ref['off'])
        for m in ['name','name_field','M2','hybrid','forced','never','full']:
            r=idx[uid,m]
            assert r['gold']==q['gold'] and r['question']==q['question'] and r['split']==split
            assert all(prior[uid,m][k]==r[k] for k in ('question','gold','split','category'))
            assert r['evidence']==ev and r['covered']==(set(ev)<=set(r['chunks']))
            assert r['same_as_forced']==(r['chunks']==idx[uid,'forced']['chunks'])
            if m in ('name','name_field'):assert list(choices[m])==r['chunks']
            if m=='hybrid':
                assert set(r['chunks'])<=set(ref['chunks']+ev) and r['same_as_forced']
                assert r['raw']==idx[uid,'forced']['raw']
            assert len(set(r['chunks']))==len(r['chunks'])==({'never':0,'full':r['off']}.get(m,4))
            assert tok.decode(r['tokens'])==r['raw']
            assert r['answer32']==r['raw'].strip().lower().rstrip('.')
            assert r['value32']==(single_value(r['answer32'],q['category'])==q['gold'])
            assert r['exact32']==(r['answer32']==q['gold'])
            assert r['visible_kv_mib']==(r['n']-64*(r['off']-len(r['chunks'])))*36*8*128*4/2**20
summary=list(csv.DictReader((p/'summary.csv').open()))
assert len(summary)==14
for saved,s in zip(summary,summarize(rows),strict=True):
    assert all(saved[k]==('' if v is None else str(v)) for k,v in s.items())
    group=[r for r in rows if r['method']==s['method'] and r['split']==s['split']]
    assert len(group)==50 and sum(prior[r['id'],r['method']]['value32'] for r in group)*2==float(saved['e43_pct'])
    assert float(saved['mean_decode_ms'])==round(mean(r['decode_ms'] for r in group),2)
    assert float(saved['max_decode_peak_mib'])==max(r['decode_peak_mib'] for r in group)
    if s['method']=='hybrid':
        print(s['split'],Counter((r['question'].split()[0],r['category'],r['value32']) for r in group))
        for m,other in [('hybrid',prior),('full',idx),('name_field',idx)]:
            print(m,Counter(r['value32']-other[r['id'],m]['value32'] for r in group))
        print('Same E43 sets',sum(r['chunks']==prior[r['id'],'hybrid']['chunks'] for r in group))
        print('Full and hybrid equal answers',sum(r['answer32']==idx[r['id'],'full']['answer32'] for r in group))
        print('visible reduction',100*(1-float(saved['visible_kv_mib'])/float(saved['full_kv_mib'])))
with (p/'paired.csv').open('w',newline='') as f:
    w=csv.writer(f)
    names=['hybrid','name_field','full','M2']
    w.writerow(['split','id','question','gold','e43_hybrid','e44_hybrid','e44_name_field','e44_full','e44_M2','hybrid_covered','hybrid_exact'])
    for r in rows:
        if r['method']=='hybrid':
            uid=r['id']
            w.writerow([r['split'],uid,r['question'],r['gold'],prior[uid,'hybrid']['answer32'],*[idx[uid,m]['answer32'] for m in names],r['covered'],r['exact32']])
